"""R8a: the f2i training collator must keep the prefix-masked labels and the EOS label."""

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/scratch/rca9780/cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "f2i"))

import f2i_input_modeling as f2i  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def test_collator_keeps_prefix_mask_and_eos_label():
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct", padding_side="right")
    tok.pad_token = tok.eos_token  # as in get_model_and_tokenizer

    # Two examples of different lengths, run through the script's own tokenize().
    examples = {
        "_findings": ["Normal.", "A much longer findings section with several more words in it."],
        "_indication": ["Cough", None],
        "_study_description": ["XR CHEST", "CT HEAD"],
        "_sex": ["F", "M"],
        "_age": ["40", None],
    }
    enc = f2i.tokenize(examples, tok, max_length=64)
    features = [{k: enc[k][i] for k in enc} for i in range(2)]
    lengths = [sum(f["attention_mask"]) for f in features]
    assert lengths[0] != lengths[1]

    batch = f2i.build_data_collator(tok)(features)

    for i, feat in enumerate(features):
        n = lengths[i]
        got = batch["labels"][i].tolist()
        # Sanity: tokenize() masked the prefix and kept the EOS label.
        assert feat["labels"][0] == -100 and feat["labels"][n - 1] == tok.eos_token_id
        # The collator must keep those labels (prefix -100, EOS kept, padding -100).
        assert got[:n] == feat["labels"][:n]
        assert all(x == -100 for x in got[n:])
