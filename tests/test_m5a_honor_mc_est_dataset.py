"""M5a: est_persona.main must honor a user-provided --mc_est_dataset."""
import argparse
import json

import pytest


class _Stop(Exception):
    pass


def _parse(est_persona, argv):
    parser = argparse.ArgumentParser()
    est_persona.add_arguments(parser)
    return parser.parse_args(argv)


@pytest.fixture
def est_persona(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    from smc import est_persona

    # main() reads the best-steering stats from a path relative to the CWD.
    stats_dir = tmp_path / "persona_vectors/persona_vectors/Llama-3.2-1B-Instruct"
    stats_dir.mkdir(parents=True)
    (stats_dir / "evil_best_steering_stats.json").write_text(
        json.dumps({"best_coef": 1.0, "best_layer": 8})
    )
    monkeypatch.chdir(tmp_path)

    # Stop main() right after path resolution, before any model loading.
    def _stop(args):
        raise _Stop

    monkeypatch.setattr(est_persona, "create_output_dir", _stop)
    return est_persona


def test_user_mc_est_dataset_is_kept(est_persona):
    args = _parse(est_persona, ["--trait", "evil", "--mc_est_dataset", "my/custom.json"])
    with pytest.raises(_Stop):
        est_persona.main(args, judge_client=None)
    assert args.mc_est_dataset == "my/custom.json"


def test_default_mc_est_dataset_is_derived(est_persona):
    args = _parse(est_persona, ["--trait", "evil"])
    with pytest.raises(_Stop):
        est_persona.main(args, judge_client=None)
    assert args.mc_est_dataset == (
        "monte_carlo_estimates/results/persona_vectors/evil/"
        "Llama-3.2-1B-Instruct_mc_est_10k.json"
    )
