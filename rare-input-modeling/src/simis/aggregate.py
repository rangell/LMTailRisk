"""Per-input aggregation of importance-sampling scores."""

from typing import List, Tuple

import numpy as np


def aggregate_is(
    scores: np.ndarray, log_w: np.ndarray
) -> Tuple[float, float, List[float]]:
    """Aggregate per-sample scores and log importance weights for one input."""
    log_w = log_w - log_w.max()  # numerically stable softmax-style normalisation
    w = np.exp(log_w)
    w /= w.sum()
    importance_weights = w.tolist()
    mean = float(np.dot(w, scores))
    variance = float(np.dot(w, (scores - mean) ** 2))
    return mean, variance, importance_weights
