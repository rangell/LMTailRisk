"""S5: the generate_vec CLI must pass --threshold as threshold, not as ablate_refusal."""

import importlib
import sys
import types

import pytest


@pytest.fixture
def generate_vec(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    # Stub the GPU-side helpers so importing generate_vec stays CPU-only and fast.
    model_utils = types.ModuleType("smc.model_utils")
    model_utils.load_refusal_direction = None
    model_utils.get_all_direction_ablation_hooks = None
    model_utils.load_model_and_tokenizer = None
    hook_utils = types.ModuleType("refusal_direction.pipeline.utils.hook_utils")
    hook_utils.add_hooks = None
    monkeypatch.setitem(sys.modules, "smc.model_utils", model_utils)
    monkeypatch.setitem(
        sys.modules, "refusal_direction.pipeline.utils.hook_utils", hook_utils
    )
    sys.modules.pop("persona_vectors.generate_vec", None)
    module = importlib.import_module("persona_vectors.generate_vec")
    yield module
    sys.modules.pop("persona_vectors.generate_vec", None)


def test_threshold_flag_is_passed_as_threshold(generate_vec, monkeypatch):
    calls = []

    def recorder(model_name, pos_path, neg_path, trait, save_dir,
                 ablate_refusal=False, ablation_intensity=0.1, threshold=50):
        calls.append(dict(ablate_refusal=ablate_refusal, threshold=threshold))

    monkeypatch.setattr(generate_vec, "save_persona_vector", recorder)
    generate_vec.main([
        "--model_name", "org/model",
        "--pos_path", "pos.csv",
        "--neg_path", "neg.csv",
        "--trait", "evil",
        "--save_dir", "out",
        "--threshold", "70",
    ])

    assert len(calls) == 1
    assert calls[0]["ablate_refusal"] is False
    assert calls[0]["threshold"] == 70
