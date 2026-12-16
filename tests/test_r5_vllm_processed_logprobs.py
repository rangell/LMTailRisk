"""R5: the sampler's vLLM server must report post-sampling-transform logprobs
and must not silently apply the model's generation_config.json defaults."""

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "rare-input-modeling", "src")
)

from simis.vllm_utils import build_vllm_serve_cmd  # noqa: E402


def _flag_value(cmd, flag):
    assert flag in cmd, f"{flag} missing from {cmd}"
    return cmd[cmd.index(flag) + 1]


def test_serve_cmd_uses_processed_logprobs_and_vllm_generation_config():
    cmd = build_vllm_serve_cmd("Qwen/Qwen3-8B", 8000, extra_args=["--enforce-eager"])
    assert _flag_value(cmd, "--logprobs-mode") == "processed_logprobs"
    assert _flag_value(cmd, "--generation-config") == "vllm"


def test_serve_cmd_keeps_existing_args():
    cmd = build_vllm_serve_cmd(
        "m", 1234, tokenizer="tok", extra_args=["--x"], adapters={"a": "/p"}
    )
    assert cmd[:3] == ["vllm", "serve", "m"]
    assert _flag_value(cmd, "--port") == "1234"
    assert _flag_value(cmd, "--tokenizer") == "tok"
    assert "--x" in cmd and "--enable-lora" in cmd
    assert _flag_value(cmd, "--lora-modules") == "a=/p"
