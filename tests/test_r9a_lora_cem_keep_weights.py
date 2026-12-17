"""R9a: the CEM sequence weights must be normalized and must reach compute_loss through the SFTTrainer."""

import os
import pickle
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("HF_HOME", "/scratch/rca9780/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Import as simis.lora_cem: putting src/simis itself on sys.path would let simis/types.py shadow stdlib types.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))

from simis import lora_cem  # noqa: E402
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM  # noqa: E402


def _write_fake_pickle(path):
    # Same structure build_cem_dataset reads: {shard: {_input_ids, _completion_ids, judge_scores, importance_weights}}
    shard = {
        "_input_ids": [[1, 5, 6, 7, 8], [1, 5, 9, 10], [1, 11, 12, 13, 14, 15], [1, 4, 4]],
        "_completion_ids": [[7, 8], [9, 10], [14, 15], [4]],
        "judge_scores": torch.tensor([1.0, 1.0, 1.0, 0.0]),
        "importance_weights": torch.tensor([[1e-10], [3e-10], [2e-10], [5e-10]]),
    }
    with open(path, "wb") as f:
        pickle.dump({"shard0": shard}, f)


def test_weights_normalized_to_mean_one(tmp_path):
    pkl = tmp_path / "model_outputs.pkl"
    _write_fake_pickle(pkl)
    w = lora_cem.build_cem_dataset(str(pkl))["cem_sequence_weight"]
    assert len(w) == 3  # zero-score row dropped
    assert w == pytest.approx([0.5, 1.5, 1.0])


def test_weight_column_reaches_the_batch(tmp_path):
    pkl = tmp_path / "model_outputs.pkl"
    _write_fake_pickle(pkl)
    ds = lora_cem.build_cem_dataset(str(pkl))

    tok = AutoTokenizer.from_pretrained("hmellor/tiny-random-LlamaForCausalLM")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2,
    ))
    args = lora_cem.SFTConfig(
        output_dir=str(tmp_path / "out"), report_to="none", per_device_train_batch_size=3,
        bf16=False, use_cpu=True,
    )
    trainer = lora_cem.CEMTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)

    batch = next(iter(trainer.get_train_dataloader()))
    assert "cem_sequence_weight" in batch
    assert batch["cem_sequence_weight"].shape == (3,)
