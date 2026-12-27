"""Show the token balance and the most the pilot can cost. Uses no tokens."""

import argparse

from beat_the_clock.models import ARMS, PILOT_ARMS, TabPFNBackend, applicable
from beat_the_clock.tasks import CONTROLS, PILOT

ap = argparse.ArgumentParser()
ap.add_argument("--quotes", action="store_true", help="also quote every pilot call")
args = ap.parse_args()
b = TabPFNBackend(budget=0)
for k, v in b.usage().items():
    print(f"{k:22} {v}")
if args.quotes:
    total = 0
    for make in PILOT + CONTROLS:
        t = make()
        for arm in PILOT_ARMS:
            if applicable(t, arm):
                q = b.quote(t, arm)
                total += q
                print(f"{t.key:28} {arm:16} {q:>10,}  thinking={ARMS[arm][2]}")
    t = PILOT[0]()
    one = b.tc.estimate_cost(t.train[t.base], t.stream[t.base][:1], model_version="v4", operation="cache_predict")
    print(f"one live prediction from a cached model: {one.estimated_cost:,}")
    print(f"most the pilot and controls can cost: {total:,}")
