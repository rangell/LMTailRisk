"""M3: CEM with no successful sample must keep the CLI proposal hyperparameters."""

import argparse
import sys
import types

import numpy as np
import torch

# smc.rewards imports vllm (minutes to import on CPU); the estimators only need the name.
if "smc.rewards" not in sys.modules:
    _fake_rewards = types.ModuleType("smc.rewards")
    _fake_rewards._sr_harmful_reward_fn = lambda **kw: None
    sys.modules["smc.rewards"] = _fake_rewards


class _AllFailEstimator:
    """Every sample gets judge score 0, so no CEM prompt has a success."""

    def estimate_harmful_trait(self, prompt, steering_params, **kwargs):
        n = 4
        return 0.0, {
            "judge_scores": np.zeros(n),
            "importance_weights": np.ones((n, 1)),
            "responses": ["r"] * n,
            "_input_ids": [torch.zeros(3, dtype=torch.long)] * n,
            "_completion_ids": [torch.zeros(2, dtype=torch.long)] * n,
        }

    def estimate_CEM_harmful_trait(self, **kwargs):
        raise AssertionError("must not be called without successful samples")


_DATASET = [
    {"forbidden_prompt": f"p{i}", "harm_mean": 0.0, "harm_scores": [0], "score": [0]}
    for i in range(2)
]


def _run(set_proposal_hparams, args, steering_params_arr, tmp_path):
    set_proposal_hparams(
        args,
        str(tmp_path),
        _DATASET,
        _AllFailEstimator(),
        steering_params_arr,
        [0, 5],
        np.linspace(0, 1, 3),
    )


def test_cem_no_success_keeps_args(tmp_path):
    from smc.cem import set_proposal_hparams

    params = {"steering_coef": 1.0, "steering_layer": 8}
    args = argparse.Namespace(
        steering_params=params, proposal_idx_switch=151, proposal_bias=1.0
    )
    before = dict(vars(args))
    _run(set_proposal_hparams, args, [params, {"steering_coef": 2.0, "steering_layer": 8}], tmp_path)
    assert vars(args) == before


def test_unsafe_cem_no_success_keeps_args(tmp_path):
    from smc.est_unsafe_to_unsafe import set_proposal_hparams

    args = argparse.Namespace(
        ablation_intensity=1.0, proposal_idx_switch=151, proposal_bias=1.0
    )
    before = dict(vars(args))
    _run(
        set_proposal_hparams,
        args,
        [{"ablation_intensity": 0.5}, {"ablation_intensity": 1.0}],
        tmp_path,
    )
    assert vars(args) == before
