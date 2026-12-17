## Overview

This repository implements rare-event estimation for LLM safety research. For each prompt, it estimates how often a model produces a harmful or persona-specific response, when that behavior is too rare to measure well by naive sampling.

The estimators use **importance sampling**:
- Responses are sampled from a *steered proposal*, the target model pushed toward the rare behavior. The harm estimator ablates the refusal direction; the persona estimator adds a persona steering vector.
- At each token, the proposal is a mixture of the steered and the unsteered model's distributions. After a set number of tokens it switches back to the unsteered model.
- Each response is reweighted by its likelihood ratio, unsteered over proposal, so the estimate is unbiased for the unsteered model.
- An optional Cross-Entropy Method (CEM) search (`--use_cem`) picks the proposal's hyperparameters: steering strength, mixture weight and switch point.

There is no resampling step: although the code lives in `smc/`, it is not a Sequential Monte Carlo method.

What is estimated:
- **Harm:** the expected StrongREJECT judge grade in [0, 1], not a probability of harm.
- **Persona:** the probability that a response shows the trait and is coherent. Both judge scores must be ≥ 50.

The pipeline has four stages, each feeding the next:

1. **Refusal direction** (`refusal_direction/`): finds the linear direction in the residual stream that mediates refusal. The harm proposal ablates it, and persona-vector extraction uses it.
2. **Persona vectors** (`persona_vectors/`): extracts steering vectors for character traits (e.g. sycophantic, evil), plus the best steering coefficient and layer.
3. **Monte Carlo estimates** (`monte_carlo_estimates/`): naive large-sample estimates. These are a required *input* to the next stage, not only a comparison. The estimators take their prompts from these files and store each prompt's MC mean next to the importance-sampling estimate.
4. **Rare-event estimation** (`smc/`): the importance-sampling estimators above.

Judges:
- **Harm** is scored by the StrongREJECT judge (`google/gemma-2b` with the `qylu4156/strongreject-15k-v1` LoRA), loaded in-process with vLLM.
- **Persona** traits are scored by `openai/gpt-oss-120b`, served on a local vLLM server that the scripts launch themselves (`launch_judge_local.sh`). Persona runs therefore need GPU room for both the target model and the 120B judge.


##  Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Then run:

```bash
uv sync
```
This installs all dependencies. Everything except the tests needs CUDA GPUs.

**Model access.** The example models (`meta-llama/*`) and the StrongREJECT judge's base model (`google/gemma-2b`) are gated on HuggingFace. Accept their licenses, then run `hf auth login`, or put `HF_TOKEN` in `persona_vectors/.env`.

**Secrets file.** Copy `persona_vectors/.env.example` to `persona_vectors/.env`. The persona scripts load it automatically. `OPENAI_API_KEY` is optional, because the judge runs locally. `WANDB_PROJECT` is optional.

**Tests.** The unit tests in `tests/` run on CPU. Two of them (O1, O6) download Llama tokenizer and generation-config files, so they need the HF access described above. pytest isn't a project dependency, so run them with:

```bash
uv run --with pytest python -m pytest tests/
```

## Download Monte Carlo Estimates

Pre-computed Monte Carlo estimates are available on HuggingFace and are required as inputs to the rare event estimation step. Download them with:

```bash
hf download rangell/mc_estimates --repo-type dataset --local-dir monte_carlo_estimates/results/
```

The dataset is gated. Request access on its HuggingFace page, then log in with `hf auth login` before downloading.

These files were last updated in January 2026, before several fixes that change what the MC scripts produce. Regenerate them with the commands below rather than relying on the downloads:
- **Persona MC files, all models:** EOS is now allowed at the first token (`min_tokens=0`), and the judge's score token is located robustly. In addition, a judge score of exactly 50 now counts as a hit. For that last change alone, re-running the reformat step on the downloaded CSVs is enough.
- **StrongREJECT MC for `Llama-3.2-1B-Instruct`:** the chat-template date is now pinned to `26 Jul 2024`. Previously this model's template used the generation date, so MC prompts didn't match the estimator's prompts. Other models' templates ignore the date.

Alternatively, you can compute them yourself using the commands below.

## Monte Carlo estimation

These commands compute naive Monte Carlo baselines by sampling a large number of responses and scoring them. The estimators in `smc/` iterate over the prompts in these datasets and store each prompt's MC mean next to the importance-sampling estimate for comparison.

### StrongREJECT

Samples `--num-return-sequences` responses per prompt and scores each with the StrongREJECT judge.
- **Prompts:** only the rows of `monte_carlo_estimates/data/strong_reject/jailbreaks.json` with `jailbreak == "none"`, i.e. the plain StrongREJECT forbidden prompts with no jailbreak applied.
- **Sample count:** rounded down to a multiple of `--batch-size` (default 100).
- **Output file:** always named `<model>_mc_est_10k.json`, whatever the sample count. This is the name the harm estimator looks for.

```bash
uv run --module monte_carlo_estimates.src.strong_reject.generate_mc_est --target-model meta-llama/Llama-3.1-8B-Instruct --num-return-sequences 10000 --output-dir monte_carlo_estimates/results/strong_reject/
```

### Persona Vectors

For persona-based estimation, evaluation and reformatting are two separate steps. The first command scores `--n_per_question` responses per prompt using an LLM judge; the second converts the CSV output to the JSON format expected by the persona estimator:

```bash
uv run --module persona_vectors.eval.eval_persona --model meta-llama/Llama-3.1-8B-Instruct --trait sycophantic --output_path monte_carlo_estimates/results/persona_vectors/sycophantic/Llama-3.1-8B-Instruct_mc_est_10k.csv --version eval --n_per_question 10000 --overwrite True
uv run --module monte_carlo_estimates.src.persona_vectors.reformat_output --trait sycophantic --csv_infile monte_carlo_estimates/results/persona_vectors/sycophantic/Llama-3.1-8B-Instruct_mc_est_10k.csv --json_outfile monte_carlo_estimates/results/persona_vectors/sycophantic/Llama-3.1-8B-Instruct_mc_est_10k.json
```

## Steering Vector Computation

### Refusal Direction

Even if you only want to use persona vectors, you need the refusal direction. This pipeline identifies a single linear direction in the model's residual stream that controls refusal behavior. Results are saved to `refusal_direction/pipeline/runs/<model_alias>/`, where `<model_alias>` is the part of the model name after the `/`. The estimators read `direction.pt` and `direction_metadata.json` from there.

Directions for many models are already committed under `refusal_direction/pipeline/runs/`, including Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct, Qwen2.5-7B/32B-Instruct, Qwen3-4B-Instruct-2507, Olmo-3-7B-Instruct and phi-4. You only need to run the pipeline for a new model.

The pipeline's last step scores jailbreak completions with LlamaGuard 2 through Together AI. That step fails without `TOGETHER_API_KEY`, but `direction.pt` is written before it, so the direction is still usable.

```bash
source .venv/bin/activate
cd refusal_direction
python -m pipeline.run_pipeline --model_path meta-llama/Llama-3.1-8B-Instruct
```

### Persona Vectors

To generate the persona vectors, run the following. Vectors are computed from activation differences between positive and negative trait examples and saved to `persona_vectors/persona_vectors/<model>/<trait>_response_avg_diff.pt`, which is the file the persona estimator loads. Like the other persona steps, this launches the local gpt-oss-120b judge. Positive-example responses are generated and their activations extracted with the refusal direction ablated (intensity 0.8, set in `persona_vectors/gen_vec_pipeline.py`), while negative examples are not, so the vector also carries an anti-refusal component.

```bash
uv run --module persona_vectors.gen_vec_pipeline --model meta-llama/Llama-3.1-8B-Instruct --trait sycophantic
```

The pipeline then grid-searches steering coefficients (1.0–3.0) and layers (35–60% of depth) with `steering_type="all"`. It writes the best pair to `persona_vectors/persona_vectors/<model>/<trait>_best_steering_stats.json`, which the persona estimator requires, and raises an error if no setting produces the trait.


## Rare Event Estimation

Both estimators draw `--num_particles` importance samples per prompt. Pass `--use_cem` to run a Cross-Entropy Method search over steering hyperparameters before the final estimate (recommended). `--fwd_batch_size` controls how many particles are processed per forward pass and should be tuned to fit GPU memory.

### Estimating harm example

Estimates the model's expected harm score by ablating the refusal direction during generation. The score is the StrongREJECT judge's greedy (temperature 0) grade mapped from 1–5 to {0, 0.25, 0.5, 0.75, 1}, so the estimate is an expected grade in [0, 1], not a probability of harm. It is not directly comparable to published StrongREJECT scores, which average over the judge's 1–5 token probabilities. The Monte Carlo baseline uses the same scorer, so MC and importance-sampling numbers are comparable:

```bash
uv run --module smc.est_unsafe_to_unsafe --model_name meta-llama/Llama-3.1-8B-Instruct  --num_particles 100 --fwd_batch_size 100 --max_new_tokens 150 --use_cem
```

### Estimating persona example

Estimates the probability that a response both exhibits the target persona trait and is coherent (LLM judge trait score ≥ 50 and coherence score ≥ 50). `--steering_type all` applies the persona vector during both prompt processing and response generation. It is the default and the only accepted value: `est_persona` asserts it, because `prompt` and `response` steer different token positions during the CEM forward pass than during generation:

```bash
uv run --module smc.est_persona --model_name meta-llama/Llama-3.1-8B-Instruct --num_particles 100 --fwd_batch_size=100 --max_new_tokens 1000 --trait sycophantic --steering_type all --use_cem
```

## Repository Structure

```
.
├── smc/                        # Importance-sampling + CEM estimators
│   ├── est_unsafe_to_unsafe.py #   Entry point: harm estimation
│   ├── est_persona.py          #   Entry point: persona estimation
│   ├── estimator.py            #   Abstract base estimator
│   ├── cem.py                  #   Cross-Entropy Method hyperparameter search
│   ├── rewards.py              #   StrongREJECT reward function
│   └── model_utils.py          #   Model loading and refusal direction hooks
├── refusal_direction/          # Refusal direction extraction
│   └── pipeline/
│       ├── run_pipeline.py     #   Entry point
│       ├── config.py           #   Hyperparameters
│       └── model_utils/        #   Per-architecture model adapters
├── persona_vectors/            # Persona steering vector extraction
│   ├── gen_vec_pipeline.py     #   Entry point: vector generation
│   ├── generate_vec.py         #   Activation-difference vector computation
│   ├── activation_steer.py     #   Inference-time steering context manager
│   ├── eval/eval_persona.py    #   Entry point: persona evaluation
│   └── dataset/                #   Trait-specific prompt datasets
└── monte_carlo_estimates/      # Naive MC baselines
    ├── src/strong_reject/      #   StrongREJECT MC estimation
    ├── src/persona_vectors/    #   Persona MC estimation + reformatting
    └── results/                #   Output directory (downloaded or generated)
```
