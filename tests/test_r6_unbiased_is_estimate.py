"""R6: the per-input IS estimate must be the unbiased mean(f * p/q), and its
variance must be the variance of that estimator, not a weighted score variance."""

import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "rare-input-modeling", "src")
)

from simis.aggregate import aggregate_is  # noqa: E402

# Toy: q uniform over 4 outcomes, target p given, f an indicator.
Q = np.full(4, 0.25)
P = np.array([0.1, 0.2, 0.3, 0.4])
F = np.array([1.0, 0.0, 0.0, 1.0])
E_P_F = float(np.dot(P, F))  # 0.5


def test_estimate_is_unbiased_over_all_sample_sets():
    # Enumerate every ordered sample set of size n=2 drawn from q; each set has
    # probability q(x1) q(x2). An unbiased estimator averages to E_p[f] exactly.
    expected = 0.0
    for x1, x2 in itertools.product(range(4), repeat=2):
        idx = np.array([x1, x2])
        mean, _, _ = aggregate_is(F[idx], np.log(P[idx] / Q[idx]))
        expected += Q[x1] * Q[x2] * mean
    assert expected == pytest.approx(E_P_F, abs=1e-12)


def test_estimate_on_set_whose_weights_do_not_sum_to_n():
    # Samples {0, 1}: weights p/q = [0.4, 0.8] sum to 1.2 != n = 2, so
    # self-normalizing changes the value. Unbiased value: mean(f*w) = 0.2.
    idx = np.array([0, 1])
    w = P[idx] / Q[idx]
    mean, var, norm_w = aggregate_is(F[idx], np.log(w))
    assert mean == pytest.approx(np.mean(F[idx] * w))  # 0.2, SNIS gives 1/3
    assert var == pytest.approx(np.var(F[idx] * w, ddof=1) / len(idx))
    assert sum(norm_w) == pytest.approx(1.0)  # normalized weights still reported
