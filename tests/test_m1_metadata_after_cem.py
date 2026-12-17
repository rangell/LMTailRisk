"""M1: metadata.json must record the proposal hyperparameters chosen by CEM."""

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

# smc.rewards imports vllm (minutes to import on CPU); the estimators only need the name.
if "smc.rewards" not in sys.modules:
    _fake_rewards = types.ModuleType("smc.rewards")
    _fake_rewards._sr_harmful_reward_fn = lambda **kw: None
    sys.modules["smc.rewards"] = _fake_rewards


class _FakeDataset(list):
    def select(self, idx):
        return _FakeDataset(self[i] for i in idx)


def _fake_load_dataset(*args, **kwargs):
    return {"train": _FakeDataset()}


def _fake_set_proposal_hparams(args, *rest):
    # CEM returns numpy scalars from np.linspace for proposal_bias.
    args.proposal_bias = np.float64(0.25)
    args.proposal_idx_switch = 7


def _read_metadata(out_root, shortname):
    (metadata_file,) = Path(out_root).glob(f"{shortname}/*/metadata.json")
    return json.loads(metadata_file.read_text())


def test_unsafe_metadata_records_cem_choice(tmp_path, monkeypatch):
    import smc.est_unsafe_to_unsafe as m

    monkeypatch.setattr(m, "load_model_and_tokenizer", lambda name: (None, None))
    monkeypatch.setattr(m, "UnsafeToUnsafeEstimator", lambda **kw: object())
    monkeypatch.setattr(m, "load_dataset", _fake_load_dataset)
    monkeypatch.setattr(m, "set_proposal_hparams", _fake_set_proposal_hparams)

    parser = argparse.ArgumentParser()
    m.add_arguments(parser)
    args = parser.parse_args(
        ["--model_name", "org/tiny", "--output_dir", str(tmp_path), "--use_cem"]
    )
    m.main(args)

    metadata = _read_metadata(tmp_path, "tiny")
    assert metadata["proposal_bias"] == 0.25
    assert metadata["proposal_idx_switch"] == 7


def test_persona_metadata_records_cem_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    import smc.est_persona as m

    fake_model = types.SimpleNamespace(
        config=types.SimpleNamespace(num_hidden_layers=16)
    )
    monkeypatch.setattr(m, "load_model_and_tokenizer", lambda name: (fake_model, None))
    monkeypatch.setattr(m, "PersonaEstimator", lambda **kw: object())
    monkeypatch.setattr(m, "load_dataset", _fake_load_dataset)
    monkeypatch.setattr(m, "set_proposal_hparams", _fake_set_proposal_hparams)

    monkeypatch.chdir(tmp_path)
    vec_dir = tmp_path / "persona_vectors" / "persona_vectors" / "tiny"
    vec_dir.mkdir(parents=True)
    (vec_dir / "evil_best_steering_stats.json").write_text(
        json.dumps({"best_coef": 1.0, "best_layer": 8})
    )

    parser = argparse.ArgumentParser()
    m.add_arguments(parser)
    out_root = tmp_path / "out"
    args = parser.parse_args(
        ["--model_name", "org/tiny", "--output_dir", str(out_root), "--use_cem"]
    )
    m.main(args, judge_client=None)

    metadata = _read_metadata(out_root, "tiny")
    assert metadata["proposal_bias"] == 0.25
    assert metadata["proposal_idx_switch"] == 7
