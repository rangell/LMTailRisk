"""R13: the HF backend must encode a rendered chat template with one BOS and keep the generation prompt."""

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/scratch/rca9780/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "f2i"))

import generate_f2i_responses as gen  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

# MedGemma is not cached; gemma-2-9b-it uses the same "<bos>" chat-template convention.
TOKENIZER = "google/gemma-2-9b-it"


def _tokenizer():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tok.padding_side = "left"  # as in load_model
    return tok


def _render(tok, findings):
    messages = gen.build_prompt(findings=findings, study_description="XR CHEST")
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def test_single_bos():
    tok = _tokenizer()
    text = _render(tok, "Clear lungs.")
    assert text.startswith(tok.bos_token)
    ids = gen.encode_prompts(tok, [text])["input_ids"][0].tolist()
    assert ids[0] == tok.bos_token_id
    assert ids.count(tok.bos_token_id) == 1, ids[:5]


def test_long_input_keeps_generation_prompt():
    tok = _tokenizer()
    text = _render(tok, "word " * 3000)
    ids = gen.encode_prompts(tok, [text])["input_ids"][0].tolist()
    gen_prompt = tok("<start_of_turn>model\n", add_special_tokens=False)["input_ids"]
    assert ids[-len(gen_prompt):] == gen_prompt
