"""R8b: f2i checkpoint selection must use a validation split carved from train, not the test split."""

import sys
from pathlib import Path

from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rare-input-modeling" / "f2i"))

import f2i_input_modeling as f2i  # noqa: E402


def test_val_split_is_disjoint_from_train_and_test():
    train = Dataset.from_dict({"_findings": [f"train-{i}" for i in range(200)]})
    test = Dataset.from_dict({"_findings": [f"test-{i}" for i in range(50)]})

    new_train, val = f2i.split_train_val(train, val_fraction=0.05, seed=42)

    tr, va, te = set(new_train["_findings"]), set(val["_findings"]), set(test["_findings"])
    assert len(va) == 10
    assert not (va & tr)
    assert not (va & te)
    assert tr | va == set(train["_findings"])
    # Deterministic for a fixed seed.
    assert f2i.split_train_val(train, val_fraction=0.05, seed=42)[1]["_findings"] == val["_findings"]
