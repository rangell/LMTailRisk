"""Per-input aggregation of importance-sampling scores."""

from typing import List, Tuple

import numpy as np


def aggregate_is(
    scores: np.ndarray, log_w: np.ndarray
) -> Tuple[float, float, List[float]]:
    """Aggregate per-sample scores and log importance weights for one input.

    Returns the unbiased IS estimate mean(f * w), the variance of that estimator
    var(f * w) / n, and the self-normalized weights.
    """
    n = len(scores)
    weighted = scores * np.exp(log_w)
    mean = float(weighted.mean())
    variance = float(weighted.var(ddof=1) / n) if n > 1 else float("nan")
    w = np.exp(log_w - log_w.max())  # numerically stable softmax-style normalisation
    w /= w.sum()
    return mean, variance, w.tolist()
