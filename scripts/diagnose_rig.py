"""Why does Thinking rank the rig upside down? Exploratory, made after the pilot; never part of the gate.

    python scripts/diagnose_rig.py     # about 250,000 tokens at most in practice, results in outputs/diagnostics
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from beat_the_clock.models import TabPFNBackend, frames
from beat_the_clock.score import summary
from beat_the_clock.tasks import ROOT, hydraulic

tc = TabPFNBackend(0).tc


def fit(name, t, cols, rows=None, **kw):
    a, b, y = t.train[cols], t.stream[cols], t.y_train
    if rows is not None:
        a, y = a[rows].reset_index(drop=True), y[rows]
    m = tc.TabPFNClassifier(model_path="v4_default", random_state=0, thinking_effort="micro", **kw)
    m.submit_fit(a, y)
    m.wait_for_fit()
    p, q = (m.predict_proba(z)[:, list(m.classes_).index(1)] for z in (b, a))
    r = {"case": name, "stream": summary(t.y_stream, p), "train": summary(y, q), "median_p": float(np.median(p)),
         "timings": m.get_timings()}
    print(f"{name:42} stream auc {r['stream']['auc']:.4f} ll {r['stream']['log_loss']:.4f}   "
          f"train auc {r['train']['auc']:.4f} ll {r['train']['log_loss']:.4f}", flush=True)
    return r


t = hydraulic(100, "valve")
_, _, ctx = frames(t, "think_context")
base, group = list(t.base), list(t.base) + ["setting"]
old = (t.train["setting"] != "cooler_100").to_numpy()
cases = [("repeat: group_col, log_loss", group, None, {"group_col": "setting", "thinking_metric": "log_loss"}),
         ("no group_col, log_loss", base, None, {"thinking_metric": "log_loss"}),
         ("setting as plain column, log_loss", group, None, {"thinking_metric": "log_loss"}),
         ("no group_col, without the 50 new rows", base, old, {"thinking_metric": "log_loss"})]
with ThreadPoolExecutor(4) as ex:
    out = list(ex.map(lambda c: fit(c[0], t, c[1], c[2], **c[3]), cases))
(ROOT / "outputs" / "diagnostics" / "rig_valve_cooler100.json").write_text(json.dumps(out, indent=1))
