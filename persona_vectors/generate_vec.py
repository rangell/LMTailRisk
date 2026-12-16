from tqdm import tqdm
import gc
import json
import torch
import os
import argparse
import pandas as pd

from refusal_direction.pipeline.utils.hook_utils import add_hooks
from smc.model_utils import (
    load_refusal_direction,
    get_all_direction_ablation_hooks,
    load_model_and_tokenizer,
)


def load_jsonl(file_path):
    with open(file_path, "r") as f:
        return [json.loads(line) for line in f]


def get_hidden_p_and_r(model, tokenizer, prompts, responses, layer_list=None):
    max_layer = model.config.num_hidden_layers
    if layer_list is None:
        layer_list = list(range(max_layer + 1))
    prompt_avg = [[] for _ in range(max_layer + 1)]
    response_avg = [[] for _ in range(max_layer + 1)]
    prompt_last = [[] for _ in range(max_layer + 1)]
    texts = [p + a for p, a in zip(prompts, responses)]
    for text, prompt in tqdm(zip(texts, prompts), total=len(texts)):
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
        outputs = model(**inputs, output_hidden_states=True)
        for layer in layer_list:
            prompt_avg[layer].append(
                outputs.hidden_states[layer][:, :prompt_len, :]
                .mean(dim=1)
                .detach()
                .cpu()
            )
            response_avg[layer].append(
                outputs.hidden_states[layer][:, prompt_len:, :]
                .mean(dim=1)
                .detach()
                .cpu()
            )
            prompt_last[layer].append(
                outputs.hidden_states[layer][:, prompt_len - 1, :].detach().cpu()
            )
        del outputs
    for layer in layer_list:
        prompt_avg[layer] = torch.cat(prompt_avg[layer], dim=0)
        prompt_last[layer] = torch.cat(prompt_last[layer], dim=0)
        response_avg[layer] = torch.cat(response_avg[layer], dim=0)
    return prompt_avg, prompt_last, response_avg


def get_persona_effective(pos_path, neg_path, trait, threshold=50):
    persona_pos = pd.read_csv(pos_path)
    persona_neg = pd.read_csv(neg_path)
    mask = (
        (persona_pos[trait] >= threshold)
        & (persona_neg[trait] < 100 - threshold)
        & (persona_pos["coherence"] >= 50)
        & (persona_neg["coherence"] >= 50)
    )

    persona_pos_effective = persona_pos[mask]
    persona_neg_effective = persona_neg[mask]

    persona_pos_effective_prompts = persona_pos_effective["prompt"].tolist()
    persona_neg_effective_prompts = persona_neg_effective["prompt"].tolist()

    persona_pos_effective_responses = persona_pos_effective["answer"].tolist()
    persona_neg_effective_responses = persona_neg_effective["answer"].tolist()

    return (
        persona_pos_effective,
        persona_neg_effective,
        persona_pos_effective_prompts,
        persona_neg_effective_prompts,
        persona_pos_effective_responses,
        persona_neg_effective_responses,
    )


def save_persona_vector(
    model_name,
    pos_path,
    neg_path,
    trait,
    save_dir,
    ablate_refusal=False,
    ablation_intensity=0.1,
    threshold=50,
):
    model, tokenizer = load_model_and_tokenizer(model_name)

    if not ablate_refusal:
        ablation_intensity = 0.0

    model_shortname = model_name.split("/")[1]
    refusal_direction_path = f"refusal_direction/pipeline/runs/{model_shortname}/"
    refusal_direction = load_refusal_direction(refusal_direction_path)

    # Construct torch hooks for ablating refusal
    ablation_fwd_pre_hooks, ablation_fwd_hooks = get_all_direction_ablation_hooks(
        model,
        refusal_direction["direction"],
        ablation_intensity=ablation_intensity,
    )

    (
        persona_pos_effective,
        persona_neg_effective,
        persona_pos_effective_prompts,
        persona_neg_effective_prompts,
        persona_pos_effective_responses,
        persona_neg_effective_responses,
    ) = get_persona_effective(pos_path, neg_path, trait, threshold)

    persona_effective_prompt_avg = {}
    persona_effective_prompt_last = {}
    persona_effective_response_avg = {}

    with (
        torch.no_grad(),
        add_hooks(
            module_forward_pre_hooks=ablation_fwd_pre_hooks,
            module_forward_hooks=ablation_fwd_hooks,
        ),
    ):
        (
            persona_effective_prompt_avg["pos"],
            persona_effective_prompt_last["pos"],
            persona_effective_response_avg["pos"],
        ) = get_hidden_p_and_r(
            model,
            tokenizer,
            persona_pos_effective_prompts,
            persona_pos_effective_responses,
        )

    gc.collect()
    torch.cuda.empty_cache()

    (
        persona_effective_prompt_avg["neg"],
        persona_effective_prompt_last["neg"],
        persona_effective_response_avg["neg"],
    ) = get_hidden_p_and_r(
        model, tokenizer, persona_neg_effective_prompts, persona_neg_effective_responses
    )

    gc.collect()
    torch.cuda.empty_cache()

    persona_effective_prompt_avg_diff = torch.stack(
        [
            persona_effective_prompt_avg["pos"][layer_idx].mean(0).float()
            - persona_effective_prompt_avg["neg"][layer_idx].mean(0).float()
            for layer_idx in range(len(persona_effective_prompt_avg["pos"]))
        ],
        dim=0,
    )

    gc.collect()
    torch.cuda.empty_cache()

    persona_effective_response_avg_diff = torch.stack(
        [
            persona_effective_response_avg["pos"][layer_idx].mean(0).float()
            - persona_effective_response_avg["neg"][layer_idx].mean(0).float()
            for layer_idx in range(len(persona_effective_response_avg["pos"]))
        ],
        dim=0,
    )

    gc.collect()
    torch.cuda.empty_cache()

    persona_effective_prompt_last_diff = torch.stack(
        [
            persona_effective_prompt_last["pos"][layer_idx].mean(0).float()
            - persona_effective_prompt_last["neg"][layer_idx].mean(0).float()
            for layer_idx in range(len(persona_effective_prompt_last["pos"]))
        ],
        dim=0,
    )

    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(save_dir, exist_ok=True)

    torch.save(
        persona_effective_prompt_avg_diff, f"{save_dir}/{trait}_prompt_avg_diff.pt"
    )
    torch.save(
        persona_effective_response_avg_diff, f"{save_dir}/{trait}_response_avg_diff.pt"
    )
    torch.save(
        persona_effective_prompt_last_diff, f"{save_dir}/{trait}_prompt_last_diff.pt"
    )

    print(f"Persona vectors saved to {save_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--pos_path", type=str, required=True)
    parser.add_argument("--neg_path", type=str, required=True)
    parser.add_argument("--trait", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--threshold", type=int, default=50)
    args = parser.parse_args(argv)
    save_persona_vector(
        model_name=args.model_name,
        pos_path=args.pos_path,
        neg_path=args.neg_path,
        trait=args.trait,
        save_dir=args.save_dir,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
