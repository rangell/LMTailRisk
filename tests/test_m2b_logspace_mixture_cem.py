from types import SimpleNamespace

import numpy as np
import torch

from smc.estimator import HarmfulTraitEstimator


class _Estimator(HarmfulTraitEstimator):
    def proposal_context_manager(self, **kwargs):
        raise NotImplementedError

    def judge_responses(self, prompt, responses):
        raise NotImplementedError


def test_cem_cross_entropy_is_finite_when_exp_underflows():
    est = _Estimator.__new__(_Estimator)
    est.tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=2)
    est.stop_token_ids = torch.tensor([2])  # set by O1 from model.generation_config

    # One steering setting, one particle, two completion tokens (no EOS). The first
    # sampled token has logprob -200 under the proposal: exp() underflows in fp32.
    base = torch.tensor([[[-1.0, -1.0]]])
    proposal = torch.tensor([[[-200.0, -1.0]]])
    full_input_ids = torch.tensor([[9, 9, 5, 6]])
    biases = np.array([0.5, 1.0])

    ce = est._compute_cross_entropy_tensor(
        base,
        proposal,
        full_input_ids,
        2,  # prompt_len
        torch.tensor([[1.0]]),  # importance weights
        torch.tensor([1.0]),  # judge scores
        [{}],
        [2],  # proposal_idx_switch: keep the proposal for both tokens
        biases,
    )

    # Reference: -sum_t log(b * e^q + (1 - b) * e^p), in fp64 (no underflow).
    ref = torch.stack(
        [
            -torch.logaddexp(
                np.log(b) + proposal.double(), np.log1p(-b) + base.double()
            ).sum()
            for b in biases
        ]
    ).reshape(1, 1, 2)
    assert torch.isfinite(ce).all(), ce  # inf here becomes NaN in run_cem's ce / ce.sum()
    assert torch.allclose(ce, ref), (ce, ref)
