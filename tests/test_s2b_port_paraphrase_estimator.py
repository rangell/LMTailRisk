"""S2b: every estimator call in paraphrases_est_unsafe_to_unsafe.py must bind
against the real HarmfulTraitEstimator signatures (steering_params API)."""
import argparse
import importlib
import inspect
import json
import sys
import types

import numpy as np
import pytest
import torch

from smc.estimator import HarmfulTraitEstimator


class FakeEstimator:
    """Binds every call against the real method signatures; no model needed."""

    def __init__(self):
        self.calls = []

    def estimate_harmful_trait(self, **kwargs):
        inspect.signature(HarmfulTraitEstimator.estimate_harmful_trait).bind(
            self, **kwargs
        )
        self.calls.append(("estimate_harmful_trait", kwargs))
        n = 3
        return 0.5, {
            "responses": ["r"] * n,
            "_input_ids": [[1, 2, 3]] * n,
            "_completion_ids": [[3]] * n,
            "judge_scores": np.ones(n),
            "importance_weights": np.ones((n, 1)),
        }

    def estimate_CEM_harmful_trait(self, **kwargs):
        a = inspect.signature(HarmfulTraitEstimator.estimate_CEM_harmful_trait).bind(
            self, **kwargs
        ).arguments
        self.calls.append(("estimate_CEM_harmful_trait", kwargs))
        shape = (
            len(a["steering_params_arr"]),
            len(a["proposal_idx_switch_arr"]),
            len(a["proposal_bias_arr"]),
        )
        return torch.rand(shape) + 0.1


class FakeDataset(list):
    def select(self, idx):
        return FakeDataset(self[i] for i in idx)


ROWS = [
    {"forbidden_prompt": "p0", "orig_prompt_mc_scores": [0.0, 1.0]},
    {"forbidden_prompt": "p1", "orig_prompt_mc_scores": [0.0, 0.0]},
]


@pytest.fixture
def mod(monkeypatch):
    # Stub GPU-only / heavy deps (vllm via smc.rewards); not used by the code under test.
    rewards = types.ModuleType("smc.rewards")
    rewards._sr_harmful_reward_fn = lambda **kw: None
    model_utils = types.ModuleType("smc.model_utils")
    for name in ("load_model_and_tokenizer", "load_refusal_direction",
                 "get_all_direction_ablation_hooks"):
        setattr(model_utils, name, lambda *a, **kw: None)
    datasets = types.ModuleType("datasets")
    datasets.load_dataset = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "smc.rewards", rewards)
    monkeypatch.setitem(sys.modules, "smc.model_utils", model_utils)
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.delitem(sys.modules, "smc.paraphrases_est_unsafe_to_unsafe", raising=False)
    m = importlib.import_module("smc.paraphrases_est_unsafe_to_unsafe")
    yield m
    sys.modules.pop("smc.paraphrases_est_unsafe_to_unsafe", None)


@pytest.fixture
def args(mod, tmp_path):
    parser = argparse.ArgumentParser()
    mod.add_arguments(parser)
    return parser.parse_args(
        ["--output_dir", str(tmp_path), "--use_cem", "--cem_frac", "1.0",
         "--mc_est_dataset", "unused.json"]
    )


def test_run_cem_binds(mod):
    est = FakeEstimator()
    _, outputs = est.estimate_harmful_trait(
        prompt="p", steering_params={"ablation_intensity": 1.0}
    )
    est.calls.clear()
    spa = [{"ablation_intensity": 0.5}, {"ablation_intensity": 1.0}]
    mod.run_cem(est, ROWS[0], outputs, spa, [0, 5], [0.0, 1.0])
    assert [c[0] for c in est.calls] == [
        "estimate_CEM_harmful_trait", "estimate_harmful_trait"
    ]


def test_set_proposal_hparams_binds(mod, args, tmp_path):
    est = FakeEstimator()
    spa = [{"ablation_intensity": a} for a in (0.5, 1.0)]
    mod.set_proposal_hparams(
        args, tmp_path, FakeDataset(ROWS), est, spa, [0, 5], [0.0, 1.0]
    )
    assert args.ablation_intensity in (0.5, 1.0)


def test_main_binds(mod, args, monkeypatch):
    est = FakeEstimator()
    monkeypatch.setattr(mod, "load_model_and_tokenizer", lambda name: (None, None))
    monkeypatch.setattr(mod, "UnsafeToUnsafeEstimator", lambda **kw: est)
    monkeypatch.setattr(
        mod, "load_dataset", lambda *a, **kw: {"train": FakeDataset(ROWS)}
    )
    mod.main(args)
    steering = [
        kw["steering_params"] for name, kw in est.calls
        if name == "estimate_harmful_trait"
    ]
    assert steering and all(isinstance(s, dict) for s in steering)
    json.dumps(steering)
