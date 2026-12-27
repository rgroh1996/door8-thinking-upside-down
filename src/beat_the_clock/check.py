"""Does Thinking still rank the new items like the cheap standard model does? Needs no labels."""

import numpy as np
from scipy.stats import rankdata


def agreement(p_standard, p_thinking) -> float:
    """Spearman correlation of the two rankings. Below zero, Thinking is sorting the items backwards."""
    a, b = rankdata(p_standard), rankdata(p_thinking)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
