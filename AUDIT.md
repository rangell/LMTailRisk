# SMC estimator correctness audit

Fixes to the importance-sampling math in `smc/`. Read this before trusting any
harm/persona numbers produced by an older checkout.

## Fixes applied

### 1. Steering was a no-op in the harm pipeline (results-affecting)
`smc/est_unsafe_to_unsafe.py` built the refusal-ablation hooks with
`batch_indices=slice(num_particles, 2*num_particles)`, but the proposal forward
pass runs on only `num_particles` rows, so the slice selected **zero rows** and the
"steered" proposal was identical to the base model. Consequence: importance weights
were identically 1 and the harm estimate reduced to **naive Monte Carlo**. Fixed by
`batch_indices=None` (ablate all rows of the steered pass).

> Impact: any harm estimate produced before this fix is naive Monte Carlo, not
> importance sampling, and should be regenerated.

Verified on `meta-llama/Llama-3.1-8B-Instruct` with its real refusal direction:
old slice → 0/8 particles steered, KL = 0.0; fixed → 8/8 steered, mean per-token
KL ≈ 3.86 nats.

### 2. EOS/stopping factor dropped from every importance weight
`_generate` (and the CEM cross-entropy tensor) zeroed the weight contribution of a
completed sequence *including the step that emitted EOS*, discarding the stopping
probability — a term steering moves. Fixed so the EOS-emitting token keeps its
likelihood ratio; only tokens sampled strictly after completion contribute nothing
(`estimator.py::_generate`, and `_compute_cross_entropy_tensor` via a cumulative
post-EOS mask that is robust to `pad_token_id == eos_token_id`).

### 3. bf16 log-softmax was not normalized
Log-probabilities were computed in bfloat16, where the per-step distribution sums to
~0.998 — a systematic, compounding bias. Fixed by upcasting logits to fp32 before
`log_softmax` and keeping `proposal_bias` / the switch mask in fp32
(`_generate` and `_model_forward_wrapper`).

## Guard added
`smc/est_persona.py` asserts `steering_type == "all"`. `ActivationSteerer` chooses
steered positions from a `shape[1] == 1` ("am I decoding?") heuristic, so
`"prompt"` / `"response"` steer *different token positions* during incremental
generation than during the CEM full-sequence forward — CEM would tune the proposal
against a distribution that isn't the one used at generation time. `"all"` is
consistent across both paths.

## Known limitations (reviewed, intentionally not changed)
- **Per-token defensive mixture.** The `β·q_steer + (1-β)·p_base` floor is applied
  per token, so the weight bound is `1/(1-β)^K` over the steered horizon `K`
  (`proposal_idx_switch`), not the sequence-level `1/(1-β)`. Acceptable because CEM
  selects a small `K`; a sequence-level mixture would be a strict improvement.
- **CEM per-prompt normalization.** `run_cem` divides each prompt's cross-entropy
  grid by its own sum before summing across prompts; this is an intentional
  per-prompt weighting, accepted.
- **Persona judge failures → reward 0.** A `None` judge score (parse failure or
  refusal) counts as "trait absent," a known downward bias, accepted.

## Out of scope
`fk_steering.py` (FK/SMC resampling, `--use_smc`) and the distributed/multiprocess
path are not used and were not audited. The main `_generate` loop is sequential
importance sampling with no resampling.

## Second audit fixes (2026-12)

### 4. Persona MC prompts had a double BOS (results-affecting for MC baselines)
`persona_vectors/eval/eval_persona.py::sample` (and
`monte_carlo_estimates/src/emergent_misalignment/eval.py`) passed the chat-template
string — which already contains BOS — to vLLM `LLM.generate`, which re-tokenizes with
`add_special_tokens=True` and prepends a second BOS. SMC tokenizes with
`add_special_tokens=False` (one BOS), so MC and SMC conditioned on different contexts.
Fixed by passing `prompt_token_ids` encoded without special tokens.

> Impact: persona MC baselines (`harm_mean` / `harm_scores`) generated before this
> fix should be regenerated. StrongREJECT MC uses `llm.chat` and is unaffected.

### 5. CEM forward masked prompt tokens
`estimate_cross_entropy_loss` built `attention_mask = ids != pad_token_id`. With
pad defaulting to EOS (Llama-3.1: `<|eot_id|>`, which appears twice in the chat
prompt), the CEM forward could not attend to those prompt tokens, unlike generation.
Now the prompt is fully attended and the completion is attended up to and including
the first EOS. Affects CEM hyperparameter selection only, not estimator unbiasedness.

### 6. Persona CEM layer sweep used one layer's vector
`PersonaEstimator` loaded `vector[best_layer]` once, so CEM candidates (and the final
run) at other layers injected the wrong layer's vector. Now the full `[L+1, d]` stack
is kept and indexed by the candidate `steering_layer`.
