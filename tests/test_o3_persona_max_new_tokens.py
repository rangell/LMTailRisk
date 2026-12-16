"""O3: est_persona --max_new_tokens must default to the persona MC generation length.

The MC default is read from eval_persona.main's signature with ast (importing
eval_persona needs vLLM).
"""
import argparse
import ast
from pathlib import Path

EVAL_PERSONA = Path(__file__).resolve().parents[1] / "persona_vectors/eval/eval_persona.py"


def _mc_max_tokens_default():
    tree = ast.parse(EVAL_PERSONA.read_text())
    main = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    args = main.args.args
    defaults = dict(zip([a.arg for a in args[-len(main.args.defaults):]], main.args.defaults))
    return ast.literal_eval(defaults["max_tokens"])


def test_max_new_tokens_default_matches_mc(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    from smc import est_persona

    parser = argparse.ArgumentParser()
    est_persona.add_arguments(parser)
    args = parser.parse_args([])
    assert args.max_new_tokens == _mc_max_tokens_default()
