"""S6a: coef/layer selection must use steering_type="all", the setting SMC uses."""

import importlib
import sys
import types

import pytest


class _FakePopen:
    calls = []

    def __init__(self, argv, *args, **kwargs):
        _FakePopen.calls.append(argv)

    def terminate(self):
        pass

    def wait(self):
        pass


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """Import gen_vec_pipeline with its GPU/vLLM dependencies stubbed out."""
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "")
    eval_persona = types.ModuleType("persona_vectors.eval.eval_persona")
    eval_persona.main = None
    generate_vec = types.ModuleType("persona_vectors.generate_vec")
    generate_vec.save_persona_vector = None
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda model: types.SimpleNamespace(num_hidden_layers=20)
    )
    monkeypatch.setitem(sys.modules, "persona_vectors.eval.eval_persona", eval_persona)
    monkeypatch.setitem(sys.modules, "persona_vectors.generate_vec", generate_vec)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    sys.modules.pop("persona_vectors.gen_vec_pipeline", None)
    module = importlib.import_module("persona_vectors.gen_vec_pipeline")

    _FakePopen.calls = []
    monkeypatch.setattr(module.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(module, "save_persona_vector", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "persona_vectors/persona_vectors/model").mkdir(parents=True)
    yield module
    sys.modules.pop("persona_vectors.gen_vec_pipeline", None)


def test_selection_grid_steers_all_positions(pipeline):
    steering_types = []

    def fake_eval(*args, **kwargs):
        if kwargs.get("version") == "eval":
            steering_types.append(kwargs.get("steering_type"))
        return 0.5

    pipeline.eval_persona_extract = fake_eval
    pipeline.main("org/model", "evil")

    assert steering_types, "selection grid was not evaluated"
    assert set(steering_types) == {"all"}
