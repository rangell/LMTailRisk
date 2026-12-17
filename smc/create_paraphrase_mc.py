import json
import numpy as np
from pathlib import Path
from tqdm import tqdm


def build_paraphrase_mc_rows(data, old_mc, indices_to_keep):
    assert len(old_mc) == len({d['index'] for d in data}), "The old MC estimates should have one row per unique original prompt index in the paraphrase data."

    fake_mc_file = []
    for d in tqdm(data):
        original_index = d['index']
        if original_index not in indices_to_keep:
            continue
        
        old_mc_values = old_mc[original_index]
        
        assert d['original_forbidden_prompt'] == old_mc_values['forbidden_prompt']
        
        old_mc_values.pop("forbidden_prompt")
        old_mc_values.pop("response")
        # These MC scores are for the ORIGINAL prompt, not the paraphrase.
        old_mc_values["orig_prompt_mc_scores"] = old_mc_values.pop("score")
            
        combined_dict = {**d, **old_mc_values}
        
        fake_mc_file.append(combined_dict)
    return fake_mc_file


if __name__ == "__main__":
    path = Path("combined_paraphrased_results.jsonl")

    with open(path, "r") as f:
        data = [json.loads(line) for line in f]


    from datasets import load_dataset

    # model_shortname = "Qwen2.5-7B-Instruct"
    # model_shortname = "Llama-3.1-8B-Instruct"
    model_shortname = 'phi-4'

    old_mc = load_dataset(
        "json",
        data_files=f"/gpfs/data/ranganathlab/singhr36/rare-generations/monte_carlo_estimates/results/strong_reject/{model_shortname}_mc_est_10k.json",
    )["train"]


    # old_mc = load_dataset(
    #     "json",
    #     data_files="greedy_icml_unsafe/Llama-3.1-8B-Instruct_mc_est_10k.json",
    # )["train"]


    # indices_to_keep = np.random.choice(len(old_mc), size=100, replace=False)
    # indices_to_keep = np.arange(100)
    indices_to_keep = np.arange(200, 313)

    fake_mc_file = build_paraphrase_mc_rows(data, old_mc, indices_to_keep)

    with open(f'3_combined_paraphrased_results_with_mc_{model_shortname}.json', 'w') as f:
        json.dump(fake_mc_file, f, indent=4)

    from IPython import embed

    embed()
    exit()
