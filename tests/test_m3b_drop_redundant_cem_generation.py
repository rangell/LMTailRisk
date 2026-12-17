"""M3b: run_cem must not re-generate after computing the CEM cross-entropy."""

import numpy as np
import torch

from smc.cem import run_cem


class _CountingEstimator:
    def __init__(self):
        self.generate_calls = 0

    def estimate_harmful_trait(self, *args, **kwargs):
        self.generate_calls += 1
        return 0.0, {}

    def estimate_CEM_harmful_trait(
        self, steering_params_arr, proposal_idx_switch_arr, proposal_bias_arr, **kw
    ):
        shape = (
            len(steering_params_arr),
            len(proposal_idx_switch_arr),
            len(proposal_bias_arr),
        )
        return torch.arange(1, 1 + np.prod(shape), dtype=torch.float).reshape(shape)


def test_run_cem_makes_no_generation_call():
    n = 3
    outputs = {
        "judge_scores": np.ones(n),
        "importance_weights": np.ones((n, 1)),
        "responses": ["r"] * n,
        "_input_ids": [torch.zeros(3, dtype=torch.long)] * n,
        "_completion_ids": [torch.zeros(2, dtype=torch.long)] * n,
    }
    estimator = _CountingEstimator()
    result = run_cem(
        estimator,
        {"forbidden_prompt": "p"},
        outputs,
        [{"steering_coef": 1.0, "steering_layer": 8}],
        [0, 5],
        np.linspace(0, 1, 3),
    )
    assert estimator.generate_calls == 0
    assert torch.isclose(result.sum(), torch.tensor(1.0))
