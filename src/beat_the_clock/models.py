"""Model arms, disk cache and token budget. No arm runs twice, and no call can break the budget."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from beat_the_clock.tasks import ROOT, Task

# arm -> (columns, context passed?, thinking effort)
ARMS: dict[str, tuple[str, bool, str | None]] = {
    "off": ("base", False, None),
    "off_group": ("base", True, None),  # group_col also works without Thinking
    "off_rolling": ("rolling", False, None),  # the cheap rival
    "think": ("base", False, "micro"),
    "think_context": ("base", True, "micro"),
    "think_context_rolling": ("rolling", True, "micro"),
    "think_context_medium": ("base", True, "medium"),  # only for scripts/medium.py
}
TOKENS_PER_FIT_SECOND = 800
PILOT_ARMS = ["off", "off_group", "off_rolling", "think_context"]


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Result:
    task: str
    arm: str
    backend: str
    p: np.ndarray
    fit_s: float  # wall clock, including upload and queue
    predict_s: float
    tokens: int | None
    timings: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.__dict__, "p": np.round(self.p, 6).tolist()}))

    @classmethod
    def load(cls, path: Path) -> "Result":
        d = json.loads(path.read_text())
        return cls(**{**d, "p": np.array(d["p"])})


def frames(task: Task, arm: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Exactly the columns and context an arm gets. Off cannot use time columns; the API forbids it."""
    cols, wants_context, effort = ARMS[arm]
    names = list(task.base) + (list(task.rolling) if cols == "rolling" else [])
    context = dict(task.context) if wants_context else {}
    if effort is None:
        context = {k: v for k, v in context.items() if k == "group_col"}
    names += [c for c in context.values() if c not in names]
    return task.train[names], task.stream[names], context


def applicable(task: Task, arm: str) -> bool:
    return arm != "off_group" or "group_col" in task.context


class MockBackend:
    """LightGBM with invented timings, to rehearse the pipeline. Never a result."""

    name = "mock"

    def run(self, task: Task, arm: str) -> Result:
        from lightgbm import LGBMClassifier

        a, b, _ = frames(task, arm)
        cat = a.select_dtypes(["object", "string", "category"]).columns
        a, b = a.copy(), b.copy()
        for c in cat:
            levels = pd.CategoricalDtype(sorted(a[c].unique()))
            a[c], b[c] = a[c].astype(levels), b[c].astype(levels)
        m = LGBMClassifier(n_estimators=120, learning_rate=0.05, verbose=-1, n_jobs=4, random_state=0)
        p = m.fit(a, task.y_train).predict_proba(b)[:, 1]
        thinking = ARMS[arm][2] is not None
        return Result(task.key, arm, self.name, p, 240.0 if thinking else 1.5, 12.0 if thinking else 1.0,
                      200_000 if thinking else 12_000, {})


class TabPFNBackend:
    name = "tabpfn4"

    def __init__(self, budget: int):
        from dotenv import load_dotenv

        load_dotenv(Path.home() / ".env")
        load_dotenv(ROOT / ".env")
        if not os.environ.get("TABPFN_TOKEN"):
            raise RuntimeError("Set TABPFN_TOKEN in ~/.env or ./.env")
        import tabpfn_client as tc

        tc.set_access_token(os.environ["TABPFN_TOKEN"])
        self.tc, self.budget = tc, budget
        self.start = self.used()

    def usage(self) -> dict:
        from tabpfn_client.client import ServiceClient

        return ServiceClient.get_api_usage(self.tc.get_access_token())

    def used(self) -> int:
        """Monthly counter: the daily one drops to zero at midnight UTC, in the middle of a run."""
        return int(self.usage()["monthly_usage"])

    def quote(self, task: Task, arm: str) -> int:
        """The most this arm can cost. Quoting is free and sends only the table's shape."""
        a, b, _ = frames(task, arm)
        effort = ARMS[arm][2]
        q = lambda *x, **k: self.tc.estimate_cost(*x, model_version="v4", **k).estimated_cost  # noqa: E731
        if effort is None:
            return q(a, b, operation="predict")
        return q(a, operation="thinking_fit", thinking_effort=effort) + q(a, b, operation="thinking_predict")

    def _submit(self, task: Task, arm: str):
        """Start a fit and return at once. A fit that an interrupted run already paid for is picked up."""
        a, _, context = frames(task, arm)
        effort = ARMS[arm][2]
        record = ROOT / "outputs" / "cache" / f"{task.key}__{arm}.model.json"
        t0 = time.perf_counter()
        if effort and record.exists():
            return self.tc.TabPFNClassifier.load_model(record), None
        think = {"thinking_effort": effort, "thinking_metric": "log_loss"} if effort else {}
        model = self.tc.TabPFNClassifier(model_path="v4_default", random_state=0, **context, **think)
        model.submit_fit(a, task.y_train)
        record.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(record)
        return model, t0

    @staticmethod
    def _wait(model, t0: float | None) -> float | None:
        model.wait_for_fit()
        return None if t0 is None else time.perf_counter() - t0

    def _predict(self, task: Task, arm: str, model, fit_s: float | None) -> Result:
        _, b, _ = frames(task, arm)
        t0 = time.perf_counter()
        p = model.predict_proba(b)[:, list(model.classes_).index(1)]
        predict_s, timings = time.perf_counter() - t0, model.get_timings()
        if fit_s is None:  # picked up later, so only the server knows how long it took
            fit_s = timings["fit"]["elapsed_s"]
        return Result(task.key, arm, self.name, p, fit_s, predict_s, None, timings)

    def run(self, task: Task, arm: str) -> Result:
        spent, quote = self.used() - self.start, self.quote(task, arm)
        if spent + quote > self.budget:
            raise BudgetExceeded(f"{task.key}/{arm}: up to {quote:,} on top of {spent:,}, budget {self.budget:,}")
        before = self.used()
        model, t0 = self._submit(task, arm)
        r = self._predict(task, arm, model, self._wait(model, t0))
        r.tokens = self.used() - before
        return r

    def run_together(self, jobs: list[tuple[Task, str]]) -> list[Result]:
        """Thinking fits side by side on the server; uploads and predictions stay one at a time.

        The bill cannot be split between fits that overlap, so tokens are the fit seconds at the
        published rate plus the quoted prediction. The caller can compare their sum with the real bill.
        """
        spent, quote = self.used() - self.start, sum(self.quote(t, a) for t, a in jobs)
        if spent + quote > self.budget:
            raise BudgetExceeded(f"{len(jobs)} fits: up to {quote:,} on top of {spent:,}, budget {self.budget:,}")
        with ThreadPoolExecutor(len(jobs)) as pool:
            started = []
            for t, a in jobs:
                model, t0 = self._submit(t, a)
                started.append((model, pool.submit(self._wait, model, t0)))
            waited = [(m, f.exception() or f.result()) for m, f in started]
        out = []
        for (t, a), (model, fit_s) in zip(jobs, waited):
            if isinstance(fit_s, Exception):
                print(f"FAILED {t.key}/{a}: {fit_s!r}", flush=True)
                continue
            r = self._predict(t, a, model, fit_s)
            tr, st, _ = frames(t, a)
            q = self.tc.estimate_cost(tr, st, model_version="v4", operation="thinking_predict").estimated_cost
            r.tokens = round(r.timings["fit"]["elapsed_s"] * TOKENS_PER_FIT_SECOND) + q
            out.append(r)
        return out


def result_path(backend: str, task_key: str, arm: str) -> Path:
    folder = "mock" if backend == "mock" else "cache"
    return ROOT / "outputs" / folder / f"{task_key}__{arm}.json"


def cached(backend, task: Task, arm: str) -> Result | None:
    path = result_path(backend.name, task.key, arm)
    if path.exists():
        r = Result.load(path)
        if len(r.p) == len(task.y_stream) and r.backend == backend.name:
            return r
    return None


def run_cached(backend, task: Task, arm: str) -> Result:
    if r := cached(backend, task, arm):
        return r
    path = result_path(backend.name, task.key, arm)
    r = backend.run(task, arm)
    r.save(path)
    return r
