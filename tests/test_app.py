"""The browser simulator must give the same costs as the Python one."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from beat_the_clock.clock import Belt, Speed, margin_from, simulate
from beat_the_clock.tasks import ROOT

JS = """
const C=require(process.argv[1]);const d=JSON.parse(require('fs').readFileSync(0));
console.log(JSON.stringify(d.map(x=>{const m=C.marginFrom(x.past,x.belt);
return C.simulate(x.policy,x.y,x.a,x.b,x.off,x.second,x.belt,m).map(r=>r.cost)})))
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_and_python_agree_on_every_item():
    rng = np.random.default_rng(0)
    cases, expected = [], []
    for k in range(40):
        y, a, b, past = rng.integers(0, 2, 300), rng.random(300), rng.random(300), rng.random(200)
        speed, hold, esc, share = 10 ** rng.uniform(-1, 2), 10 ** rng.uniform(0, 4), rng.integers(1, 50), rng.uniform(0, 0.9)
        off, second = (rng.uniform(0, 5), 1.0), (rng.uniform(1, 600), rng.uniform(0, 30))
        belt = Belt(speed, hold, share, cost_escape=float(esc))
        policy = ["ship_blind", "reflex", "chute", "hold_all"][k % 4]
        expected.append(simulate(policy, y, a, b, Speed(*off), Speed(*second), belt, margin_from(past, belt))[0])
        cases.append({"policy": policy, "y": y.tolist(), "a": a.tolist(), "b": b.tolist(), "past": past.tolist(),
                      "off": dict(zip(("fit_s", "predict_s"), off)), "second": dict(zip(("fit_s", "predict_s"), second)),
                      "belt": {"secondsPerItem": speed, "maxHoldS": hold, "chuteShare": share, "costEscape": float(esc),
                               "costScrap": 1, "costHold": 0.02}})
    r = subprocess.run(["node", "-e", JS, str(ROOT / "app" / "clock.js")], input=json.dumps(cases), text=True,
                       capture_output=True, check=True)
    np.testing.assert_allclose(json.loads(r.stdout), expected, atol=1e-9)
