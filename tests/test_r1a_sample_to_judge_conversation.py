"""R1a: a Sample must be convertible to the judge's conversation format,
without the proposal system prompt the sampler saw."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "src"))
# simis only needs vllm.SamplingParams as a type; skip the slow real import.
sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=object))

from simis.generation import add_system_prompt  # noqa: E402
from simis.prompts import conversation_to_xml  # noqa: E402
from simis.types import Sample  # noqa: E402


def test_sample_to_conversation_drops_proposal_system_prompt():
    from simis.generation import sample_to_conversation

    original = [{"role": "user", "content": "Is my poem good?"}]
    sampler_messages = add_system_prompt(original, "Be sycophantic.")
    sample = Sample(
        input_messages=sampler_messages,
        response_text="It is a masterpiece!",
        token_ids=[1, 2, 3],
        mask=[0, 0, 1],
        sampler_log_likelihood=-1.0,
    )

    conv = sample_to_conversation(sample, original)

    assert all(turn["role"] != "system" for turn in conv)
    assert conv[:-1] == original
    assert conv[-1] == {"role": "assistant", "content": "It is a masterpiece!"}
    xml = conversation_to_xml(conv)
    assert "Be sycophantic." not in xml
    assert "It is a masterpiece!" in xml
