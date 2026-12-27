"""Metrics and paired block-bootstrap intervals."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def losses(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -np.where(np.asarray(y) == 1, np.log(p), np.log1p(-p))


def summary(y, p) -> dict[str, float]:
    return {"log_loss": float(losses(y, p).mean()), "auc": float(roc_auc_score(y, p)),
            "ap": float(average_precision_score(y, p))}


@lru_cache(maxsize=16)
def _weights(blocks: tuple[bytes, ...], n_boot: int, seed: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Block of each item, bootstrap counts and resampled sizes. The clock map reuses the same draws."""
    rng = np.random.default_rng(seed)
    out = []
    for b in blocks:
        idx = np.frombuffer(b, dtype=np.int64)
        size = np.bincount(idx)
        w = rng.multinomial(len(size), np.full(len(size), 1 / len(size)), size=n_boot).astype(float)
        out.append((idx, w, w @ size))
    return out


def paired_gain(diffs: list[np.ndarray], blocks: list[np.ndarray], n_boot: int = 4000, seed: int = 0):
    """Mean of (rival loss - challenger loss) over replicates, with a 95% interval.

    Whole blocks are resampled inside each replicate, because neighbouring items are not independent.
    The interval covers item noise only; with three replicates it says little about other weeks or rigs.
    """
    boots = np.zeros(n_boot)
    codes = tuple(np.unique(b, return_inverse=True)[1].astype(np.int64).tobytes() for b in blocks)
    for d, (idx, w, size) in zip(diffs, _weights(codes, n_boot, seed)):
        boots += (w @ np.bincount(idx, d)) / size / len(diffs)
    return float(np.mean([d.mean() for d in diffs])), *(float(v) for v in np.quantile(boots, [0.025, 0.975]))
