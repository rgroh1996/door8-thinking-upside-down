"""Run the pilot, the controls or all arms. Finished calls are cached, so a rerun costs nothing.

    python scripts/run.py --backend mock                      # rehearsal with LightGBM, no tokens
    python scripts/run.py --backend tabpfn4 --budget 3000000  # the real thing
"""

import argparse

from beat_the_clock.models import ARMS, PILOT_ARMS, BudgetExceeded, MockBackend, TabPFNBackend, applicable, cached, result_path, run_cached
from beat_the_clock.score import summary
from beat_the_clock.tasks import CONTROLS, PILOT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "tabpfn4"], required=True)
    ap.add_argument("--budget", type=int, default=0, help="hard token limit for this run")
    ap.add_argument("--stage", choices=["pilot", "controls", "full"], default="pilot")
    ap.add_argument("--only", default="", help="run only tasks whose name contains this")
    ap.add_argument("--arm", choices=list(ARMS), help="run only this arm")
    ap.add_argument("--parallel", type=int, default=4, help="Thinking fits on the server at the same time")
    a = ap.parse_args()
    backend = MockBackend() if a.backend == "mock" else TabPFNBackend(a.budget)
    tasks = {"pilot": PILOT, "controls": CONTROLS, "full": PILOT + CONTROLS}[a.stage]
    arms = [x for x in ARMS if not x.endswith("medium")] if a.stage == "full" else PILOT_ARMS
    arms = [x for x in arms if a.arm in (None, x)]
    made = [t for t in (f() for f in tasks) if a.only in t.key]
    # Cheap arms first, then one replicate of every dataset before the second of any.
    order = sorted(((i, t, arm) for i, t in enumerate(made) for arm in arms if applicable(t, arm)),
                   key=lambda x: (ARMS[x[2]][2] is not None, x[0] % 3, x[0]))
    todo = [(t, arm) for _, t, arm in order if ARMS[arm][2] and not cached(backend, t, arm)]
    together = a.backend == "tabpfn4" and a.parallel > 1
    later = {(t.key, arm) for t, arm in todo} if together else set()
    try:
        for _, t, arm in order:
            if (t.key, arm) not in later:
                show(t, arm, run_cached(backend, t, arm))
        if together:
            for i in range(0, len(todo), a.parallel):
                batch, before = todo[i:i + a.parallel], backend.used()
                results = {(r.task, r.arm): r for r in backend.run_together(batch)}
                for t, arm in batch:
                    if r := results.get((t.key, arm)):
                        r.save(result_path(backend.name, t.key, arm))
                        show(t, arm, r)
                print(f"billed {backend.used() - before:,}, computed {sum(r.tokens for r in results.values()):,}", flush=True)
    except BudgetExceeded as e:
        print("STOPPED before spending:", e)


def show(t, arm, r) -> None:
    s = summary(t.y_stream, r.p)
    queue = (r.timings.get("fit") or {}).get("queue_wait_s")
    print(f"{t.key:28} {arm:22} log_loss {s['log_loss']:.4f}  auc {s['auc']:.4f}  ap {s['ap']:.4f}  "
          f"fit {r.fit_s:6.1f}s  queue {queue}  predict {r.predict_s:5.1f}s  tokens {r.tokens}", flush=True)


if __name__ == "__main__":
    main()
