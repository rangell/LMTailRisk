"""M5b: with CEM off, --ablation_intensity must have hooks even if it is not in
--ablation_intensities (otherwise proposal_context_manager raises KeyError)."""
import pytest


class _Stop(Exception):
    pass


def test_ablation_intensity_outside_list_has_hooks(monkeypatch, tmp_path):
    from smc import est_unsafe_to_unsafe as est
    from smc.estimator import HarmfulTraitEstimator

    def _base_init(self, args, model, tokenizer):  # skip the CUDA vocab mask
        self.args, self.model, self.tokenizer = args, model, tokenizer

    monkeypatch.setattr(HarmfulTraitEstimator, "__init__", _base_init)
    monkeypatch.setattr(est, "load_refusal_direction", lambda path: {"direction": None})
    monkeypatch.setattr(
        est, "get_all_direction_ablation_hooks", lambda *a, **k: ([], [])
    )
    monkeypatch.setattr(est, "load_model_and_tokenizer", lambda name: (None, None))

    class _Probe(est.UnsafeToUnsafeEstimator):
        def __init__(self, args, model, tokenizer):
            super().__init__(args, model, tokenizer)
            # What the non-CEM estimate path does with args.ablation_intensity.
            self.proposal_context_manager(args.ablation_intensity)
            raise _Stop

    monkeypatch.setattr(est, "UnsafeToUnsafeEstimator", _Probe)
    monkeypatch.setattr(
        "sys.argv",
        ["est", "--ablation_intensity", "0.25", "--output_dir", str(tmp_path)],
    )
    args = est.get_args()
    assert 0.25 not in args.ablation_intensities

    with pytest.raises(_Stop):
        est.main(args)
