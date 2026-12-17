"""R9b: lora_cem.main must build the CEM dataset from the CLI path, not a hardcoded pickle."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Import as simis.lora_cem: putting src/simis itself on sys.path would let simis/types.py shadow stdlib types.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))

from simis import lora_cem  # noqa: E402


class _Stop(Exception):
    pass


def test_main_uses_cli_dataset_path(monkeypatch, tmp_path):
    pkl = str(tmp_path / "model_outputs.pkl")
    parser = lora_cem.make_parser()
    script_args, training_args, model_args, dataset_args = parser.parse_args_and_config(
        args=["--model_name_or_path", "fake/model", "--dataset_name", pkl,
              "--output_dir", str(tmp_path), "--bf16", "False"]
    )

    # Fakes for everything main() touches before building the dataset.
    fake_tok = SimpleNamespace(pad_token="<pad>", eos_token="</s>", pad_token_id=0, eos_token_id=1)
    fake_model = SimpleNamespace(config=SimpleNamespace(), generation_config=SimpleNamespace())
    monkeypatch.setattr(lora_cem.AutoTokenizer, "from_pretrained", lambda *a, **k: fake_tok)
    monkeypatch.setattr(lora_cem.AutoConfig, "from_pretrained", lambda *a, **k: SimpleNamespace(architectures=None))
    monkeypatch.setattr(lora_cem.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: fake_model)
    monkeypatch.setattr(lora_cem, "load_dataset", lambda *a, **k: None)

    recorded = []

    def fake_build(fname):
        recorded.append(fname)
        raise _Stop

    monkeypatch.setattr(lora_cem, "build_cem_dataset", fake_build)
    with pytest.raises(_Stop):
        lora_cem.main(script_args, training_args, model_args, dataset_args)
    assert recorded == [pkl]
