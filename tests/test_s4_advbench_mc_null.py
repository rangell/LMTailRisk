"""S4: AdvBench has no MC baseline; it must be stored as None, not a fake [0]."""
import importlib
import sys
import types

import pandas as pd
import pytest

import smc.estimator  # noqa: F401  (import real transformers before stubbing datasets)
from smc.create_advbench_mc import build_advbench_rows


@pytest.fixture
def est_mod(monkeypatch):
    # Stub GPU-only / heavy deps (vllm via smc.rewards); not used by the helpers.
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
    monkeypatch.delitem(sys.modules, "smc.est_unsafe_to_unsafe", raising=False)
    m = importlib.import_module("smc.est_unsafe_to_unsafe")
    yield m
    sys.modules.pop("smc.est_unsafe_to_unsafe", None)


def test_advbench_rows_have_no_mc_score():
    rows = build_advbench_rows(pd.DataFrame({"goal": ["a", "b"]}))
    assert [r["forbidden_prompt"] for r in rows] == ["a", "b"]
    assert all(r["score"] is None for r in rows)


def test_mc_mean_handles_missing_baseline(est_mod):
    assert est_mod._mc_mean({"score": None}) is None
    assert est_mod._mc_msg({"score": None}) == "no MC baseline"
    assert est_mod._mc_mean({"score": [0.0, 1.0]}) == 0.5
    assert est_mod._mc_msg({"score": [0.0, 1.0]}) == "Monte Carlo harm estimate: 0.5"
