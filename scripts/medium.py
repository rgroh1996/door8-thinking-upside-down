"""Does the flip also happen at Thinking's normal level? The rules are in outputs/replication/PLAN.md.

    python scripts/medium.py --budget 4500000            # finished runs are kept, so a rerun costs nothing
    python scripts/medium.py --budget 4500000 --only 1   # just the first case, to see what one run costs
    python scripts/medium.py                             # no tokens, only the table
"""

import argparse
import json
import time

from beat_the_clock.check import agreement
from beat_the_clock.models import Result, TabPFNBackend, result_path
from beat_the_clock.score import summary
from beat_the_clock.tasks import CONTROLS, PILOT, ROOT

ARM = "think_context_medium"
ORDER = ["valve-cooler100", "valve-cooler3", "accumulator-cooler3", "accumulator-cooler20",  # backwards at micro
         "valve-cooler20", "accumulator-cooler100"]


def load(t, arm):
    path = result_path("tabpfn4", t.key, arm)
    return Result.load(path) if path.exists() else None


def fit_all(todo, budget):
    backend, dearest = TabPFNBackend(budget), 0
    for t in todo:
        spent, quote = backend.used() - backend.start, backend.quote(t, ARM)
        most = 2 * dearest if dearest else quote  # the quote is far above the real bill, so use it only until we know one
        if spent + most > budget:
            print(f"STOPPED before {t.key}: {spent:,} used, this run may need {most:,}, budget {budget:,}")
            break
        backend.budget = spent + quote  # the rule above decides; the backend's own stricter rule must not
        before = backend.used()
        for attempt in range(4):
            try:
                r = backend.run(t, ARM)
                break
            except Exception as e:  # the next attempt picks up the same fit, it is not paid twice
                print(f"{t.key} attempt {attempt + 1}: {e!r}"[:400], flush=True)
                if attempt == 3:
                    raise
                time.sleep(60)
        r.tokens = backend.used() - before
        r.save(result_path("tabpfn4", t.key, ARM))
        dearest = max(dearest, r.tokens)
        print(f"{t.key}: {r.tokens:,} tokens, fit {r.fit_s:.0f} s, auc {summary(t.y_stream, r.p)['auc']:.4f}", flush=True)
    print(f"spent {backend.used() - backend.start:,}")


def report(tasks):
    rows = []
    for t in tasks:
        off, micro, medium = (load(t, a) for a in ("off", "think_context", ARM))
        if not medium:
            print(f"{t.key:27} missing")
            continue
        auc = {k: summary(t.y_stream, r.p)["auc"] for k, r in (("standard", off), ("micro", micro), ("medium", medium))}
        rows.append({"task": t.key, **{f"{k}_auc": v for k, v in auc.items()}, "agreement": agreement(off.p, medium.p),
                     "micro_fit_s": micro.fit_s, "medium_fit_s": medium.fit_s, "micro_tokens": micro.tokens, "medium_tokens": medium.tokens})
        r = rows[-1]
        print(f"{t.key:27} standard {auc['standard']:.3f}  micro {auc['micro']:.3f}  medium {auc['medium']:.3f}  "
              f"agreement {r['agreement']:+.2f}  fit {r['medium_fit_s']:.0f} s  tokens {r['medium_tokens']:,}")
    bad, good = ([r["agreement"] < 0 for r in rows if (r["medium_auc"] < 0.5) == b] for b in (True, False))
    print(f"backwards at medium: {len(bad)} of {len(rows)}; check: caught {sum(bad)} of {len(bad)}, false alarms {sum(good)} of {len(good)}")
    (ROOT / "outputs" / "replication" / "summary_medium.json").write_text(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=int, default=0, help="token limit; 0 runs nothing")
    ap.add_argument("--only", type=int, default=6, help="stop after this many cases")
    a = ap.parse_args()
    by_key = {t.key: t for t in (f() for f in [*PILOT[:3], *CONTROLS])}
    tasks = [by_key[f"rig_{k}"] for k in ORDER]
    if a.budget:
        fit_all([t for t in tasks[:a.only] if not load(t, ARM)], a.budget)
    report(tasks)


if __name__ == "__main__":
    main()
