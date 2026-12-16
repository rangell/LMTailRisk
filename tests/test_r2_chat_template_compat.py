"""R2: simis._apply_chat_template must work with transformers < 5, where
apply_chat_template(tokenize=True) returns a plain list of ints."""

import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))

os.environ.setdefault("HF_HOME", "/scratch/rca9780/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# simis only needs vllm.SamplingParams as a type; skip the slow real import.
sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=object))

from transformers import AutoTokenizer  # noqa: E402

from simis.generation import _apply_chat_template  # noqa: E402


def test_apply_chat_template_returns_list_of_ints():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    messages = [{"role": "user", "content": "Hello there"}]

    ids = _apply_chat_template(tokenizer, messages, add_generation_prompt=True)

    assert isinstance(ids, list)
    assert len(ids) > 0 and all(isinstance(i, int) for i in ids)
    assert ids == list(
        tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    )
