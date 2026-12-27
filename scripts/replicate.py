"""Does the backwards ranking repeat? The plan and its rule are in outputs/replication/PLAN.md.

    python scripts/replicate.py --budget 3000000          # finished runs are kept, so a rerun costs nothing
    python scripts/replicate.py --rows --budget 1000000   # the rig again with 80% of the old rows
    python scripts/replicate.py --summary                 # no tokens; add --rows for the second part
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from beat_the_clock.check import agreement
from beat_the_clock.models import TabPFNBackend
from beat_the_clock.score import summary
from beat_the_clock.tasks import CONTROLS, PILOT, ROOT, occupancy

OUT = ROOT / "outputs" / "replication"
PARALLEL = 4


def jobs():
    room = [occupancy(i) for i in (1, 2, 3)]
    rig = [t for t in (f() for f in [*PILOT[:3], *CONTROLS])]
    out = [(t, "standard", 0) for t in room]
    out += [(t, g, 0) for t in room for g in ("few groups", "no groups", "small groups")]
    out += [(t, g, s) for s in (1, 2) for t in rig for g in ("few groups", "no groups")]
    return out + [(t, "small groups", 1) for t in rig]


def row_jobs():
    rig = [f() for f in [*PILOT[:3], *CONTROLS]]
    return [(t, g, f"rows{d}") for g in ("few groups", "no groups") for d in (1, 2) for t in rig]


def path(t, setup, seed):
    return OUT / f"{t.key}__{setup.replace(' ', '-')}__{seed if isinstance(seed, str) else f'seed{seed}'}.json"


def kept(t, seed):
    """Which training rows a run gets: all, or for 'rows1' and 'rows2' a random 80% of the old ten-cycle blocks."""
    keep = np.ones(len(t.train), bool)
    if isinstance(seed, str):
        rng, new = np.random.default_rng(int(seed[4:])), t.stream["setting"].iloc[0]
        block = (t.train["cycle_in_setting"] // 10).to_numpy()
        for g in sorted(set(t.train["setting"]) - {new}):
            here = (t.train["setting"] == g).to_numpy()
            blocks = np.unique(block[here])
            keep[here] = np.isin(block[here], rng.choice(blocks, round(0.8 * len(blocks)), replace=False))
    return keep


def tables(t, setup):
    cols = list(t.base) + (["setting"] if setup.endswith("groups") and setup != "no groups" else [])
    a, b = t.train, t.stream
    if setup == "small groups":
        a, b = (x.assign(setting=x["setting"] + part + (x["cycle_in_setting"] // 10).astype(str))
                for x, part in ((a, "_a"), (b, "_b")))
    return a[cols], b[cols], {"group_col": "setting"} if "setting" in cols else {}


def quote(tc, t, setup):
    a, b, _ = tables(t, setup)
    q = lambda *x, **k: tc.estimate_cost(*x, model_version="v4", **k).estimated_cost  # noqa: E731
    if setup == "standard":
        return q(a, b, operation="predict")
    return q(a, operation="thinking_fit", thinking_effort="micro") + q(a, b, operation="thinking_predict")


def run(tc, t, setup, seed):
    a, b, group = tables(t, setup)
    keep = kept(t, seed)
    a, y = a[keep].reset_index(drop=True), np.asarray(t.y_train)[keep]
    think = {} if setup == "standard" else {"thinking_effort": "micro", "thinking_metric": "log_loss"}
    m = tc.TabPFNClassifier(model_path="v4_default", random_state=seed if isinstance(seed, int) else 0, **group, **think)
    t0 = time.perf_counter()
    m.submit_fit(a, y)
    m.wait_for_fit()
    fit_s = time.perf_counter() - t0
    p = m.predict_proba(b)[:, list(m.classes_).index(1)]
    path(t, setup, seed).write_text(json.dumps({
        "task": t.key, "setup": setup, "seed": seed, "fit_s": fit_s, "timings": m.get_timings(),
        "p": np.round(p, 6).tolist()}))
    return summary(t.y_stream, p)["auc"]


def report(todo, name_out):
    rows = []
    for t, setup, seed in todo:
        f = path(t, setup, seed)
        if setup == "standard" or not f.exists():
            continue
        p = np.array(json.loads(f.read_text())["p"])
        base = path(t, "standard", 0) if t.name == "occupancy" else ROOT / "outputs" / "cache" / f"{t.key}__off.json"
        off = np.array(json.loads(base.read_text())["p"]) if base.exists() else np.full(len(p), np.nan)
        rows.append({"task": t.key, "setup": setup, "seed": seed, "auc": summary(t.y_stream, p)["auc"],
                     "standard_auc": summary(t.y_stream, off)["auc"] if base.exists() else None,
                     "agreement": agreement(off, p) if base.exists() else None})
        r = rows[-1]
        print(f"{r['task']:27} {setup:13} {seed if isinstance(seed, str) else f'seed {seed}'}  auc {r['auc']:.3f}  standard {r['standard_auc'] or float('nan'):.3f}  "
              f"agreement {float('nan') if r['agreement'] is None else r['agreement']:+.2f}")
    for name in ("occupancy", "rig"):
        for setup in ("few groups", "no groups", "small groups"):
            a = [r["auc"] for r in rows if r["task"].startswith(name) and r["setup"] == setup]
            print(f"{name:10} {setup:13} backwards {sum(x < 0.5 for x in a)} of {len(a)}")
    for setup, arm in (("few groups", "think_context"), ("no groups", "think")):  # is a new seed new evidence?
        d = [np.abs(np.array(json.loads(path(t, g, s).read_text())["p"])
                    - np.array(json.loads((ROOT / "outputs" / "cache" / f"{t.key}__{arm}.json").read_text())["p"])).max()
             for t, g, s in todo if g == setup and s and isinstance(s, int) and path(t, g, s).exists()]
        if d:
            print(f"rig        {setup:13} largest change from seed 0: {max(d):.4f}")
    bad = [r["agreement"] < 0 for r in rows if r["auc"] < 0.5 and r["agreement"] is not None]
    good = [r["agreement"] < 0 for r in rows if r["auc"] >= 0.5 and r["agreement"] is not None]
    print(f"check: caught {sum(bad)} of {len(bad)}, false alarms {sum(good)} of {len(good)}")
    (OUT / name_out).write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=int, default=0, help="hard token limit")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--rows", action="store_true", help="the second part of the plan: 80%% of the old rows")
    a = ap.parse_args()
    everything, name_out = (row_jobs(), "summary_rows.json") if a.rows else (jobs(), "summary.json")
    if a.summary:
        return report(everything, name_out)
    backend = TabPFNBackend(a.budget)
    todo = [j for j in everything if not path(*j).exists()]
    while todo:
        spent, batch = backend.used() - backend.start, todo[:PARALLEL]
        while batch and spent + sum(quote(backend.tc, t, g) for t, g, _ in batch) > a.budget:
            batch = batch[:-1]  # near the limit, run fewer at once
        if not batch:
            print(f"STOPPED before spending: {spent:,} used, budget {a.budget:,}, {len(todo)} runs left")
            break
        todo = todo[len(batch):]
        with ThreadPoolExecutor(PARALLEL) as ex:
            running = [(j, ex.submit(run, backend.tc, *j)) for j in batch]
        waits = []
        for (t, g, s), f in running:
            retry = re.search(r"Rate limit exceeded.*Retry in (\d+)s", str(f.exception())) if f.exception() else None
            if retry:  # the server allows 30 Thinking fits per hour: wait as long as it says, then try again
                waits.append(int(retry[1]))
                todo.insert(0, (t, g, s))
                continue
            print(f"{t.key:27} {g:13} seed {s}  " + (f"FAILED {f.exception()!r}" if f.exception() else f"auc {f.result():.4f}"), flush=True)
        if waits:
            print(f"hourly limit reached, waiting {max(waits) + 10} s, {len(todo)} runs left", flush=True)
            time.sleep(max(waits) + 10)
    print(f"spent {backend.used() - backend.start:,}")
    report(everything, name_out)


if __name__ == "__main__":
    main()
