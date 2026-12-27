"""Turn cached predictions into the go / no-go decision and the clock map."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from beat_the_clock.clock import Belt, Speed, margin_from, simulate
from beat_the_clock.models import Result, applicable, result_path
from beat_the_clock.score import losses, paired_gain, summary
from beat_the_clock.tasks import Task

RIVALS = ["off", "off_group", "off_rolling"]
CHALLENGER = "think_context"
REPLICATES = 3  # no GO from a half-finished pilot
POLICIES = ["ship_blind", "reflex", "chute", "hold_all"]


def load(tasks: list[Task], backend: str) -> dict[str, dict[str, dict[str, Result]]]:
    out: dict = defaultdict(lambda: defaultdict(dict))
    for t in tasks:
        for arm in [*RIVALS, "think", "think_context", "think_context_rolling"]:
            f = result_path(backend, t.key, arm)
            if applicable(t, arm) and f.exists():
                out[t.name][t.replicate][arm] = Result.load(f)
    return out


def gate(tasks: list[Task], res) -> list[dict]:
    """Rule fixed before any TabPFN-4 result was seen.

    GO if Thinking with context has a lower log loss than the best standard arm on at least one
    dataset and the 95% interval of the gain excludes zero. The best rival is picked with hindsight,
    which favours the rival.
    """
    rows = []
    for name in dict.fromkeys(t.name for t in tasks):
        ts = [t for t in tasks if t.name == name and CHALLENGER in res[name][t.replicate]]
        if not ts:
            continue
        rivals = [a for a in RIVALS if all(a in res[name][t.replicate] for t in ts)]
        loss = {a: np.mean([losses(t.y_stream, res[name][t.replicate][a].p).mean() for t in ts])
                for a in [*rivals, CHALLENGER]}
        best = min(rivals, key=loss.get)
        d = [losses(t.y_stream, res[name][t.replicate][best].p)
             - losses(t.y_stream, res[name][t.replicate][CHALLENGER].p) for t in ts]
        gain, lo, hi = paired_gain(d, [t.block for t in ts])
        rows.append({"dataset": name, "replicates": len(ts), "best_rival": best, "rival_loss": loss[best],
                     "think_loss": loss[CHALLENGER], "gain": gain, "lo": lo, "hi": hi, "go": lo > 0 and len(ts) == REPLICATES,
                     "wins": int(sum(x.mean() > 0 for x in d)),
                     "metrics": {a: {k: float(np.mean([summary(t.y_stream, res[name][t.replicate][a].p)[k]
                                                       for t in ts])) for k in ("log_loss", "auc", "ap")}
                                 for a in loss},
                     "tokens": {a: [res[name][t.replicate][a].tokens for t in ts] for a in loss}})
    return rows


def clock_costs(tasks: list[Task], res, name: str, reflex_arm: str, belt: Belt, second_arm: str = CHALLENGER):
    """Mean cost per 1,000 items for every policy, plus the paired gain of the chute over reflex."""
    ts = [t for t in tasks if t.name == name and second_arm in res[name][t.replicate]]
    if len(ts) < 2:
        raise ValueError(f"{name}: need two replicates, because the margin comes from the others")
    cost: dict[str, list[np.ndarray]] = {p: [] for p in POLICIES}
    used = []
    for t in ts:
        r = res[name][t.replicate]
        past = np.concatenate([res[name][o.replicate][reflex_arm].p for o in ts if o is not t])
        a, b = r[reflex_arm], r[second_arm]
        for p in POLICIES:
            c, log = simulate(p, t.y_stream, a.p, b.p, Speed(a.fit_s, a.predict_s), Speed(b.fit_s, b.predict_s),
                              belt, margin_from(past, belt))
            cost[p].append(c)
            if p == "chute":
                used.append(log["second_used"].mean())
    diff = [a - b for a, b in zip(cost["reflex"], cost["chute"])]
    gain, lo, hi = paired_gain(diff, [t.block for t in ts])
    return {"cost": {p: float(1000 * np.mean([c.mean() for c in v])) for p, v in cost.items()},
            "chute_gain": 1000 * gain, "lo": 1000 * lo, "hi": 1000 * hi, "second_used": float(np.mean(used))}
