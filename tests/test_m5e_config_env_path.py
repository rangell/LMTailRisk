"""M5e: persona_vectors/config.py must (a) read persona_vectors/.env regardless of the
CWD and (b) not crash at import when OPENAI_API_KEY is missing (the judge is a local
vLLM server, so no OpenAI key is needed)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "HF_TOKEN")}
    env["PYTHONPATH"] = str(REPO)
    env.update(extra)
    return env


def test_import_judge_without_openai_key(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-c", "import persona_vectors.judge"],
        cwd=tmp_path,  # no .env here
        env=_env(HF_TOKEN="dummy"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]


def test_env_file_next_to_config_is_loaded(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    shutil.copy(REPO / "persona_vectors/config.py", pkg / "config.py")
    (pkg / ".env").write_text("OPENAI_API_KEY=from-dotenv\nHF_TOKEN=hf-dotenv\n")
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    proc = subprocess.run(
        [sys.executable, "-c",
         "import runpy, os; runpy.run_path(%r); print(os.environ.get('OPENAI_API_KEY'))"
         % str(pkg / "config.py")],
        cwd=cwd,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert proc.stdout.strip().splitlines()[-1] == "from-dotenv"
