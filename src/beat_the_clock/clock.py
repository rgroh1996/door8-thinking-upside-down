"""The belt. Items arrive on a real clock while the models are still fitting.

ship_blind  nobody inspects until Thinking is ready ("just wait for the better model")
reflex      standard TabPFN-4 decides everything
chute       standard decides the clear items; close calls wait in a holding chute for the second look
hold_all    every item waits for the second look

An item in the chute waits at most `max_hold_s`. If the second look is not back by then, the
standard decision stands. Costs are in units of one needlessly scrapped good item.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Belt:
    seconds_per_item: float = 2.0
    max_hold_s: float = 300.0
    chute_share: float = 0.2  # share of items the chute may take
    chute_slots: int = 10_000
    cost_escape: float = 10.0
    cost_scrap: float = 1.0
    cost_hold: float = 0.02  # per held item

    @property
    def threshold(self) -> float:
        """Scrap when the expected escape costs more than the scrap."""
        return self.cost_scrap / (self.cost_scrap + self.cost_escape)


@dataclass(frozen=True)
class Speed:
    fit_s: float
    predict_s: float


def _cost(scrap: np.ndarray, y: np.ndarray, b: Belt) -> np.ndarray:
    return np.where(scrap, (y == 0) * b.cost_scrap, (y == 1) * b.cost_escape)


def closeness(p: np.ndarray, threshold: float) -> np.ndarray:
    logit = lambda q: np.log(q / (1 - q))  # noqa: E731
    return np.abs(logit(np.clip(p, 1e-6, 1 - 1e-6)) - logit(threshold))


def margin_from(p_past: np.ndarray, belt: Belt) -> float:
    """How close to the threshold counts as a close call. Set on past predictions, never on the live stream."""
    return float(np.quantile(closeness(np.asarray(p_past), belt.threshold), belt.chute_share))


def simulate(policy: str, y, p_off, p_second, off: Speed, second: Speed, belt: Belt, margin: float = np.inf):
    """Return per-item cost and a log of what happened to each item."""
    y, p_off, p_second = (np.asarray(v) for v in (y, p_off, p_second))
    n = len(y)
    arrive = np.arange(n) * belt.seconds_per_item
    off_scrap, second_scrap = p_off >= belt.threshold, p_second >= belt.threshold
    # Before the standard model is up, nobody can inspect anything: those items ship blind.
    off_live, second_live = arrive >= off.fit_s, arrive >= second.fit_s
    held = np.zeros(n, bool)
    second_used = np.zeros(n, bool)
    if policy == "ship_blind":
        scrap, second_used = second_live & second_scrap, second_live
    elif policy == "reflex":
        scrap = off_live & off_scrap
    elif policy in ("chute", "hold_all"):
        wants = np.ones(n, bool) if policy == "hold_all" else off_live & (closeness(p_off, belt.threshold) <= margin)
        # The second look starts when both the item and the model are there.
        ready = np.maximum(arrive, second.fit_s) + second.predict_s
        leave = np.minimum(ready, arrive + belt.max_hold_s)
        held = wants.copy()
        if wants.sum() > belt.chute_slots:  # only then can the chute be full
            in_chute: list[float] = []
            for i in np.flatnonzero(wants):
                in_chute = [t for t in in_chute if t > arrive[i]]
                held[i] = len(in_chute) < belt.chute_slots
                if held[i]:
                    in_chute.append(leave[i])
        second_used = held & (ready <= arrive + belt.max_hold_s)
        scrap = np.where(second_used, second_scrap, off_live & off_scrap)
    else:
        raise ValueError(policy)
    cost = _cost(scrap, y, belt) + held * belt.cost_hold
    return cost, {"arrive": arrive, "scrap": scrap, "held": held, "second_used": second_used,
                  "escaped": (~scrap) & (y == 1), "wasted": scrap & (y == 0)}
