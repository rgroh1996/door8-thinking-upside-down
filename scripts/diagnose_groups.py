"""When does group_col turn Thinking upside down, and would a cheap check have caught it?

Exploratory, made after the pilot; never part of the gate. Results go to outputs/diagnostics.

    python scripts/diagnose_groups.py alarm      # score every fitted Thinking model on its own training rows
    python scripts/diagnose_groups.py trigger    # refit the rig with other groups
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from beat_the_clock.models import TabPFNBackend, frames
from beat_the_clock.score import summary
from beat_the_clock.tasks import CONTROLS, PILOT, ROOT

OUT = ROOT / "outputs" / "diagnostics"
tc = TabPFNBackend(0).tc


def p1(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def alarm(job):
    """AUC on at most 2,000 training rows. A sound model is well above 0.5 on rows it was fitted on."""
    t, arm = job
    a, _, _ = frames(t, arm)
    m = tc.TabPFNClassifier.load_model(ROOT / "outputs" / "cache" / f"{t.key}__{arm}.model.json")
    m.wait_for_fit()  # the record was saved while the fit was still running
    rows = np.sort(np.random.default_rng(0).choice(len(a), min(2000, len(a)), replace=False))
    y, p = t.y_train[rows], p1(m, a.iloc[rows].reset_index(drop=True))
    r = {"task": t.key, "arm": arm, "train": summary(y, p)}
    print(f"{t.key:27} {arm:22} train auc {r['train']['auc']:.4f}", flush=True)
    return r


def trigger(job):
    t, case = job
    cols = list(t.base) + ["setting"]
    a, b, y, ys = t.train, t.stream, t.y_train, t.y_stream
    new = np.arange(len(a)) >= len(a) - 50  # the 50 labels from the new setting, all one class
    if case == "two old groups only":
        a, y = a[~new], y[~new]
    elif case == "new group has both classes":
        take = np.linspace(0, len(b) - 1, 50).astype(int)
        rest = np.setdiff1d(np.arange(len(b)), take)
        a, y = pd.concat([a[~new], b.iloc[take]]), np.r_[y[~new], ys[take]]
        b, ys = b.iloc[rest], ys[rest]
    elif case == "many small groups":  # ten cycles in a row
        a, b = a.copy(), b.copy()
        for x in (a, b):
            x["setting"] = x["setting"] + "_" + (x["cycle_in_setting"] // 10).astype(str)
    a, b = a[cols].reset_index(drop=True), b[cols].reset_index(drop=True)
    m = tc.TabPFNClassifier(model_path="v4_default", random_state=0, group_col="setting",
                            thinking_effort="micro", thinking_metric="log_loss")
    m.submit_fit(a, y)
    m.wait_for_fit()
    r = {"task": t.key, "case": case, "groups": int(a["setting"].nunique()), "stream": summary(ys, p1(m, b)),
         "train": summary(y, p1(m, a))}
    print(f"{t.key:27} {case:28} groups {r['groups']:4} stream auc {r['stream']['auc']:.4f} "
          f"ll {r['stream']['log_loss']:.4f}  train auc {r['train']['auc']:.4f}", flush=True)
    return r


if __name__ == "__main__":
    what = sys.argv[1]
    tasks = [f() for f in PILOT + CONTROLS]
    if what == "alarm":
        f, jobs = alarm, [(t, a) for t in tasks for a in ("think", "think_context", "think_context_rolling")]
    else:
        f, jobs = trigger, [(t, c) for c in ("two old groups only", "new group has both classes", "many small groups")
                            for t in tasks if t.name.startswith("rig")]
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(f, jobs))
    OUT.mkdir(exist_ok=True)
    (OUT / f"{what}.json").write_text(json.dumps(out, indent=1))
