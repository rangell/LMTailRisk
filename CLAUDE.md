# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Rare-event estimation for LLM safety research. The goal is to estimate the probability that a model
emits a harmful or persona-specific output when that behavior is too rare to measure by naive sampling.
The core technique is importance sampling (there is no resampling, so despite the `smc/` name it is
not Sequential Monte Carlo): generate under a *steered* proposal
distribution that makes the rare behavior common, then reweight each completion by the likelihood ratio
against the *base* (unsteered) model so the estimate stays unbiased. A Cross-Entropy Method (CEM) search
tunes the proposal's hyperparameters first.

See `README.md` for the full, ordered command list to reproduce results end-to-end. This file covers the
architecture and the non-obvious things.

## Environment & commands

- Python ≥3.12, managed with `uv`. Install with `uv sync`. GPUs (CUDA) are required for everything in `smc/`.
- Run entry points as modules, e.g. `uv run --module smc.est_persona ...` (not as file paths).
- Secrets live in `persona_vectors/.env` (copy from `persona_vectors/.env.example`): `HF_TOKEN`, and
  optionally `OPENAI_API_KEY` (only for OpenAI-hosted judges) and `WANDB_PROJECT`. `HF_TOKEN` is read via `os.getenv` in `smc/model_utils.py`.
- `refusal_direction/` is a **vendored sub-project with its own venv and requirements** (`setup.sh`). It is
  NOT run through `uv`. Activate the repo venv and run it from inside its directory:
  `cd refusal_direction && python -m pipeline.run_pipeline --model <hf_model>`.
- CPU unit tests live in `tests/` (one file per audit fix). pytest is not a dependency, so run them with
  `uv run --with pytest python -m pytest tests/`. There is no linter or CI. End-to-end checks mean invoking the
  relevant estimator on GPUs.

## The four stages (each feeds the next)

1. **`refusal_direction/`** — extracts the single linear direction in the residual stream that mediates
   refusal. Output artifacts go to `refusal_direction/pipeline/runs/<model_alias>/`, with the selected
   direction at `direction.pt`. Required even if you only care about persona estimation (the harm
   estimator loads it). `model_alias` is derived inside the sub-project's config.
2. **`persona_vectors/`** — computes steering vectors for character traits (sycophantic, evil, …) as
   activation differences between positive/negative examples. `gen_vec_pipeline.py` also grid-searches
   coefficient × layer and writes `<trait>_best_steering_stats.json` alongside the `.pt` vector under
   `persona_vectors/persona_vectors/<model_shortname>/`.
3. **`monte_carlo_estimates/`** — naive large-N sampling baselines. These are *inputs*, not just
   comparisons: the estimators iterate over the MC dataset's prompts and reuse its per-prompt harm
   scores. Download pre-computed ones from HuggingFace (`rangell/mc_estimates`) or regenerate. Persona MC
   is a two-step eval→reformat (CSV→JSON) flow.
4. **`smc/`** — the estimators themselves (below).

Path conventions are hardcoded from `model_shortname = model_name.split("/")[1]`. The `main()` in each
estimator assembles the MC-dataset / steering-vector / steering-params paths from this shortname, so
outputs from earlier stages must sit at the expected locations.

## Estimator core (`smc/`)

`smc/estimator.py` defines the abstract `HarmfulTraitEstimator`. All the importance-sampling math lives
here in `_generate()`; subclasses only supply two things:

- `proposal_context_manager(**steering_params)` — a context manager whose forward passes produce the
  *steered* proposal distribution.
- `judge_responses(prompt, responses)` — returns a per-particle reward tensor in [0, 1]. Persona rewards
  are 0/1, so the persona estimate is a probability. Harm rewards are the greedy StrongREJECT grade
  (1–5 mapped to {0, .25, .5, .75, 1}), so the harm estimate is an *expected grade*, not P(harmful), and
  is not comparable to published StrongREJECT scores (which probability-weight the 1–5 tokens).

Two concrete estimators, each a CLI entry point:

- **`est_unsafe_to_unsafe.py`** (`UnsafeToUnsafeEstimator`) — proposal = base model with the refusal
  direction *ablated* via forward hooks (`get_all_direction_ablation_hooks`, from the refusal_direction
  hook utils). Reward = StrongREJECT harmfulness judge (`smc/rewards.py`). Optional LoRA path instead of
  ablation.
- **`est_persona.py`** (`PersonaEstimator`) — proposal = base model with a persona steering vector added
  via `persona_vectors/activation_steer.py::ActivationSteerer`. Reward = LLM judge scoring both trait and
  coherence ≥50 (`persona_vectors/judge.py`). `--steering_type` must be `all` (asserted in `main`):
  `prompt`/`response` steer different positions in the CEM full-sequence forward than during generation.

Key mechanics inside `_generate()` (read this before touching the estimator):

- Two `StaticCache`s and two forward passes per token — one base, one proposal. The proposal is the
  probability mixture `proposal_bias * q + (1 - proposal_bias) * p`, computed in log space with `logaddexp`
  (`mix_proposal_logprobs`) to avoid fp32 underflow. After `proposal_idx_switch` tokens
  the proposal reverts to the base distribution.
- Per-token log importance weight = `base_logprob(next) - proposal_logprob(next)`, accumulated per
  particle. Final estimate = `mean(judge_score * exp(sum log weights))`. `prompt_kl` = mean negative log
  weight.
- `--num_particles` is the sample size; `--fwd_batch_size` chunks particles across forward passes to fit
  GPU memory (the estimator loops over batches when `num_particles > fwd_batch_size`). `--low_vram_cache`
  enables cache offloading.
- `--max_new_tokens` fixes the generation length; the loop always runs the full length, padding completed
  sequences.

## CEM proposal tuning (`smc/cem.py`; the harm estimator has its own copy in `est_unsafe_to_unsafe.py`)

With `--use_cem`, `set_proposal_hparams()` runs before the real estimate. It sweeps a grid of
`steering_params` (coef × layer), `proposal_idx_switch`, and `proposal_bias` over a fraction
(`--cem_frac`) of the MC dataset, computes a cross-entropy tensor via
`estimator.estimate_cross_entropy_loss()`, and `argmin`s it to pick the single best
(steering_params, idx_switch, bias), writing them back onto `args`. If no CEM sample succeeds (all-zero CE), the CLI
values are kept. The chosen values are re-written to `metadata.json`. Recommended; without it the defaults
from the CLI args are used directly.

## Judge server (`smc/client.py`)

The persona judge runs on a **local vLLM OpenAI-compatible server that the scripts launch as a
subprocess**. The harm estimator does not use it: its StrongREJECT judge (`google/gemma-2b` + LoRA) is
loaded in-process with vLLM in `smc/rewards.py`.
`JudgeClient` is a context manager: it runs `launch_judge_local.sh` (serves `openai/gpt-oss-120b`,
tensor-parallel over all visible GPUs), scrapes the server IP from stdout, hands back an `AsyncOpenAI`
client, and tears the server down on exit. So a persona run needs enough GPU headroom for *both* the
target model and the judge model. Override the script with `--judge_launch_script`.

## Distributed / multi-process

`smc/utils.py` has SLURM/torchrun-aware helpers (`is_main_process`, `wait_for_everyone`,
`setup_distributed`). The judge is only launched on the main process. Note `load_model_and_tokenizer`
currently `assert False`s in the distributed branch — the tested path is single-process, `device_map="auto"`.
