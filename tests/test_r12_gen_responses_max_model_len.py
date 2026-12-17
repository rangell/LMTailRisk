"""R12: gen_responses must not pass "--max-model-len None" to vLLM when the
flag is omitted (vLLM fails to parse it and the script polls for ~1000s)."""

import os
import sys
import types

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "rare-input-modeling", "scripts")
)

# gen_responses imports transformers only for an unused tokenizer; stub it if it
# isn't already loaded so this CPU test stays fast, then restore sys.modules.
_stubbed = "transformers" not in sys.modules
if _stubbed:
    sys.modules["transformers"] = types.SimpleNamespace(AutoTokenizer=object)
try:
    from gen_responses import vllm_extra_args  # noqa: E402
finally:
    if _stubbed:
        del sys.modules["transformers"]


def test_no_max_model_len_when_unset():
    argv = vllm_extra_args(None)
    assert "None" not in argv
    assert "--max-model-len" not in argv


def test_max_model_len_passed_when_set():
    assert vllm_extra_args(8192) == ["--max-model-len", "8192"]
