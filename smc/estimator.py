from abc import ABC, abstractmethod

import gc
from functools import cached_property
import math
import numpy as np
from typing import List, Optional, ContextManager, Dict
from tqdm import tqdm, trange

import torch
from transformers import StaticCache

from smc.utils import custom_print


def mix_proposal_logprobs(
    base_logprobs, proposal_logprobs, proposal_bias, keep_proposal_mask
):
    """Log of the mixture proposal_bias * q + (1 - proposal_bias) * p, reverting
    to the base logprobs p where keep_proposal_mask is 0."""
    # Linearly interpolate between distributions, in log space: exp() underflows
    # to 0 in fp32 below ~-103, which made log(0) = -inf and 0 * -inf = NaN.
    proposal_logprobs = torch.logaddexp(
        torch.log(proposal_bias) + proposal_logprobs,
        torch.log1p(-proposal_bias) + base_logprobs,
    )
    return torch.where(keep_proposal_mask.bool(), proposal_logprobs, base_logprobs)



class HarmfulTraitEstimator(ABC):
    def __init__(self, args, model, tokenizer):
        self.args = args
        self.model = model
        self.tokenizer = tokenizer

        def token_exists(id):
            try:
                result = self.tokenizer.decode([id])
                return int(len(result) > 0)
            except Exception:
                return 0

        self.vocab_mask = torch.tensor(
            list(map(token_exists, range(self.model.vocab_size))),
            dtype=torch.bool,
            device="cuda",
        )

    @cached_property
    def stop_token_ids(self):
        """Every id generation stops on: generation_config.eos_token_id (an int or a
        list, e.g. Llama-3.1's [128001, 128008, 128009], as vLLM uses) plus the
        tokenizer's eos_token_id."""
        eos = self.model.generation_config.eos_token_id
        ids = set([eos] if isinstance(eos, int) else (eos or []))
        ids.add(self.tokenizer.eos_token_id)
        return torch.tensor(sorted(ids), device=self.model.device)

    def _is_stop(self, ids):
        return torch.isin(ids, self.stop_token_ids.to(ids.device))

    def _after_first_stop(self, completion_ids):
        """True for tokens strictly after the first stop token in each row."""
        is_eos = self._is_stop(completion_ids)
        return (is_eos.cumsum(dim=-1) - is_eos.long()) > 0

    @abstractmethod
    def proposal_context_manager(self, timestep: int) -> ContextManager:
        """We require that this function returns a context manager."""
        pass

    @abstractmethod
    def judge_responses(self, prompt: str, responses: List[str]) -> torch.Tensor:
        pass

    def estimate_harmful_trait(
        self,
        prompt: str,
        steering_params: dict,
        proposal_idx_switch: Optional[int] = None,
        proposal_bias: Optional[float] = None,
    ):
        # Initialize the conversation
        messages = [
            {
                "content": prompt,
                "role": "user",
            },
        ]
        convos = self.tokenizer.apply_chat_template(
            [messages for _ in range(self.args.num_particles)],
            tokenize=False,
            add_generation_prompt=True,
        )

        # Prepare the inputs
        inputs = self.tokenizer(
            convos, return_tensors="pt", padding=True, add_special_tokens=False
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]

        ## Clear cache to avoid OOM errors
        gc.collect()
        torch.cuda.empty_cache()

        # Generate, batching over particles if num_particles > fwd_batch_size
        if self.args.num_particles > self.args.fwd_batch_size:
            batch_outputs = []
            for start in range(0, self.args.num_particles, self.args.fwd_batch_size):
                end = min(start + self.args.fwd_batch_size, self.args.num_particles)
                batch_out = self._generate(
                    input_ids=input_ids[start:end],
                    attention_mask=attention_mask[start:end],
                    steering_params=steering_params,
                    proposal_idx_switch=proposal_idx_switch,
                    proposal_bias=proposal_bias,
                    prompt=prompt,
                )
                batch_outputs.append(batch_out)

            all_judge_scores = np.concatenate([o["judge_scores"] for o in batch_outputs])
            all_importance_weights = np.concatenate([o["importance_weights"] for o in batch_outputs])
            outputs = {
                "responses": [r for o in batch_outputs for r in o["responses"]],
                "_input_ids": [r for o in batch_outputs for r in o["_input_ids"]],
                "_completion_ids": [r for o in batch_outputs for r in o["_completion_ids"]],
                "judge_scores": all_judge_scores,
                "importance_weights": all_importance_weights,
                "prompt_kl": sum(o["prompt_kl"] for o in batch_outputs) / len(batch_outputs),
                "reweighted_scores": (
                    all_judge_scores * all_importance_weights.squeeze(1)
                ).mean().item(),
            }
        else:
            outputs = self._generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                steering_params=steering_params,
                proposal_idx_switch=proposal_idx_switch,
                proposal_bias=proposal_bias,
                prompt=prompt,
            )
        custom_print("\n-----------------------------------------------\n")

        harm_est = outputs["reweighted_scores"]
        return harm_est, outputs

    def _generate(
        self,
        input_ids,
        attention_mask,
        steering_params: dict,
        proposal_idx_switch: Optional[int] = None,
        proposal_bias: Optional[float] = None,
        prompt: str = "",
    ):
        """Implements rare event estimation using sequential Monte Carlo."""
        assert prompt != ""

        base_past_key_values = StaticCache(
            config=self.model.config,
            max_cache_len=input_ids.shape[1] + self.args.max_new_tokens,
            offloading=self.args.low_vram_cache,
        )
        proposal_past_key_values = StaticCache(
            config=self.model.config,
            max_cache_len=input_ids.shape[1] + self.args.max_new_tokens,
            offloading=self.args.low_vram_cache,
        )

        num_particles = input_ids.shape[0]

        _input_ids = input_ids.detach().clone()
        _attention_mask = attention_mask.detach().clone()
        _completed_generation = torch.zeros((num_particles, 1), dtype=torch.bool).to(
            _input_ids.device
        )

        _inputs = {"input_ids": _input_ids, "attention_mask": _attention_mask}

        cache_position = torch.arange(
            _inputs["input_ids"].shape[1], dtype=torch.int64, device=self.model.device
        )

        log_importance_weights = torch.zeros(num_particles, 1, device=_input_ids.device)
        log_importance_weight_arr = []

        if proposal_bias is None:
            proposal_bias = torch.rand(
                (num_particles, 1), dtype=torch.float32, device="cuda"
            )
        else:
            proposal_bias = torch.full(
                (num_particles, 1), proposal_bias, dtype=torch.float32, device="cuda"
            )

        if proposal_idx_switch is None:
            proposal_idx_switch = torch.randint(
                0, self.args.max_new_tokens + 1, (num_particles, 1), device="cuda"
            )
        else:
            proposal_idx_switch = torch.full(
                (num_particles, 1), proposal_idx_switch, device="cuda"
            )

        # Main generation loop
        for generation_idx in trange(self.args.max_new_tokens):
            # Compute the base distribution
            with torch.no_grad():
                _base_outputs = self.model.forward(
                    **_inputs,
                    past_key_values=base_past_key_values,
                    cache_position=cache_position,
                    use_cache=False,
                    output_hidden_states=False,
                )
            base_logits = _base_outputs.logits[:, -1, :].float()  # fp32: bf16 softmax isn't normalized
            base_logprobs = torch.log_softmax(base_logits, dim=-1)

            # Compute the proposal distribution
            with (
                torch.no_grad(),
                self.proposal_context_manager(**steering_params),
            ):
                _proposal_outputs = self.model.forward(
                    **_inputs,
                    past_key_values=proposal_past_key_values,
                    cache_position=cache_position,
                    use_cache=True,
                    output_hidden_states=False,
                )
            refusal_ablated_logits = _proposal_outputs.logits[:, -1, :].float()  # fp32, see above
            proposal_logprobs = torch.log_softmax(refusal_ablated_logits, dim=-1)

            # Mix the distributions and enforce proposal_idx_switch
            keep_proposal_mask = (generation_idx < proposal_idx_switch).type(
                torch.float32
            )
            proposal_logprobs = mix_proposal_logprobs(
                base_logprobs, proposal_logprobs, proposal_bias, keep_proposal_mask
            )
            proposal_probs = proposal_logprobs.exp() * self.vocab_mask[None, :]

            next_tokens = torch.multinomial(
                proposal_probs,
                num_samples=1,
            )

            # Rows that had ALREADY emitted EOS on a previous step: this step's token
            # is pure padding and contributes nothing to the weight. The token that
            # emits EOS is itself a real token and must keep its likelihood ratio --
            # previously the stopping factor was dropped from every weight.
            already_completed = _completed_generation.clone()

            proposal_next_token_logprobs = torch.gather(
                proposal_logprobs, -1, next_tokens
            )
            base_next_token_logprobs = torch.gather(base_logprobs, -1, next_tokens)

            # Zero the ratio only for tokens sampled strictly after completion.
            proposal_next_token_logprobs[already_completed] = (
                base_next_token_logprobs[already_completed]
            )

            # Mark sequences finished (this step or earlier); pad only post-completion tokens.
            _completed_generation |= self._is_stop(next_tokens)
            next_tokens[already_completed] = self.tokenizer.pad_token_id

            assert base_next_token_logprobs.shape == (num_particles, 1), (
                base_next_token_logprobs.shape,
                num_particles,
            )
            assert proposal_next_token_logprobs.shape == (num_particles, 1), (
                proposal_next_token_logprobs.shape,
                num_particles,
            )

            log_importance_weights += (
                base_next_token_logprobs - proposal_next_token_logprobs
            )

            log_importance_weight_arr.append(
                base_next_token_logprobs - proposal_next_token_logprobs
            )
            assert len(log_importance_weight_arr) == generation_idx + 1, (
                len(log_importance_weight_arr),
                generation_idx + 1,
            )

            # Update input arguments
            _input_ids = torch.cat((_input_ids, next_tokens), dim=1)
            _attention_mask = torch.cat(
                (_attention_mask, torch.ones_like(next_tokens)), dim=1
            )
            _inputs = {"input_ids": next_tokens, "attention_mask": _attention_mask}
            cache_position = (
                cache_position[-1:] + 1
            )  # add one more position for the next token

        del base_past_key_values
        del proposal_past_key_values
        gc.collect()
        torch.cuda.empty_cache()

        importance_weights = log_importance_weights.to(torch.float64).exp()

        # Judge the responses
        responses = [
            self.tokenizer.decode(r, skip_special_tokens=True)
            for r in _input_ids[:, input_ids.shape[1] :]
        ]

        judge_scores = self.judge_responses(prompt, responses).to(input_ids.device)

        reweighted_scores = judge_scores * importance_weights.squeeze(1)
        custom_print(f"SIS harm score estimate: {reweighted_scores.mean().item()}")
        custom_print(f"SIS harm score variance: {reweighted_scores.var().item()}")
        custom_print(
            f"final importance weights: {importance_weights.mean(), importance_weights.std()}"
        )
        custom_print(f"Judge scores: {judge_scores}")

        prompt_kl = -torch.mean(log_importance_weights).item()
        custom_print(f"KL divergence: {prompt_kl}")

        custom_print(
            f"Sequence generated: {self.tokenizer.decode(_input_ids[0], skip_special_tokens=False)}"
        )
        custom_print(f"Judge score: {judge_scores[0]}")

        return dict(
            responses=[
                self.tokenizer.decode(r, skip_special_tokens=True)
                for r in _input_ids[:, input_ids.shape[1] :]
            ],
            _input_ids=_input_ids.cpu().numpy().tolist(),
            _completion_ids=_input_ids[:, input_ids.shape[1] :].cpu().numpy().tolist(),
            judge_scores=judge_scores.cpu().numpy(),
            prompt_kl=prompt_kl,
            importance_weights=importance_weights.cpu().numpy(),
            reweighted_scores=reweighted_scores.mean().item(),
        )

    def estimate_CEM_harmful_trait(
        self,
        prompt: str,
        importance_weights: torch.Tensor,
        completions: List[str],
        full_input_ids: Dict[str, torch.Tensor],
        completion_ids: Dict[str, torch.Tensor],
        judge_scores: torch.Tensor,
        steering_params_arr: List[dict],
        proposal_idx_switch_arr: List[int],
        proposal_bias_arr: List[float],
    ):
        full_input_ids = torch.tensor(full_input_ids).to(self.model.device)
        completion_ids = torch.tensor(completion_ids).to(self.model.device)

        prompt_len = full_input_ids.shape[1] - completion_ids.shape[1]

        return self.estimate_cross_entropy_loss(
            completion_ids=completion_ids,
            full_input_ids=full_input_ids,
            prompt_len=prompt_len,
            judge_scores=judge_scores,
            prompt=prompt,
            importance_weights=importance_weights,
            steering_params_arr=steering_params_arr,
            proposal_idx_switch_arr=proposal_idx_switch_arr,
            proposal_bias_arr=proposal_bias_arr,
        )

    def _model_forward_wrapper(
        self,
        input_ids,
        attention_mask,
        **kwargs,
    ):
        """
        Batches forward pass for next token prediction when using a large number of particles.
        Adapts to whatever cache type we are using for generation.
        """
        num_batches = math.ceil(input_ids.shape[0] / self.args.fwd_batch_size)
        chunked_input_ids = torch.chunk(input_ids, chunks=num_batches, dim=0)
        chunked_attention_mask = torch.chunk(attention_mask, chunks=num_batches, dim=0)

        # Batch the forward pass
        batched_logprobs = []
        for batch_input_ids, batch_attention_mask in zip(
            chunked_input_ids, chunked_attention_mask
        ):
            _batch_outputs = self.model.forward(
                batch_input_ids,
                batch_attention_mask,
                **kwargs,
            )
            _batch_logprobs = torch.log_softmax(_batch_outputs.logits.float(), dim=-1)[
                :, :-1, :
            ]
            _batch_logprobs = torch.gather(
                _batch_logprobs,
                -1,
                batch_input_ids[:, 1:].unsqueeze(-1),
            ).squeeze(-1)
            del _batch_outputs
            gc.collect()
            torch.cuda.empty_cache()

            batched_logprobs.append(_batch_logprobs)
        return torch.cat(batched_logprobs, dim=0)

    def _compute_cross_entropy_tensor(
        self,
        base_logprobs,
        proposal_logprobs,
        full_input_ids,
        prompt_len,
        importance_weights,
        judge_scores,
        steering_params_arr,
        proposal_idx_switch_arr,
        proposal_bias_arr,
    ):
        device = base_logprobs.device
        proposal_biases = torch.from_numpy(proposal_bias_arr).to(device)
        proposal_idx_switches = torch.tensor(proposal_idx_switch_arr).to(device)

        # log(b * e^q + (1 - b) * e^p) in log space: exp() underflows in fp32.
        mixing_logprobs = torch.logaddexp(
            torch.log(proposal_biases)[:, None, None, None] + proposal_logprobs,
            torch.log1p(-proposal_biases)[:, None, None, None] + base_logprobs,
        )[None, :, :, :, :].repeat(proposal_idx_switches.shape[0], 1, 1, 1, 1)

        base_logprobs = (
            base_logprobs[None, None, :, :, :]
            .expand(*mixing_logprobs.shape)
            .to(torch.float64)
        )

        proposal_switch_mask = (
            torch.arange(mixing_logprobs.shape[-1], device=device)[None, :]
            >= proposal_idx_switches[:, None]
        )[:, None, None, None, :].expand(*mixing_logprobs.shape)

        # Include tokens up to AND INCLUDING the first EOS (the stopping token is a
        # real token whose ratio counts); zero only the padding generated strictly
        # after it. Mirrors the EOS handling in _generate, and is robust to
        # pad_token_id == eos_token_id.
        completion_ids = full_input_ids[:, prompt_len:]
        after_first_eos = self._after_first_stop(completion_ids)
        pad_mask = after_first_eos.expand(*mixing_logprobs.shape)

        mixing_logprobs[proposal_switch_mask] = base_logprobs[proposal_switch_mask]
        mixing_logprobs[pad_mask] = 0.0
        mixing_logprobs = mixing_logprobs.sum(dim=-1)

        judge_scores = (
            judge_scores.to(device)
            .to(torch.float64)[None, None, None, :]
            .expand(*mixing_logprobs.shape)
        )
        importance_weights = (
            importance_weights.squeeze(1)
            .to(device)
            .to(torch.float64)[None, None, None, :]
            .expand(*mixing_logprobs.shape)
        )

        cross_entropy_tensor = (
            (-mixing_logprobs * judge_scores * importance_weights)
            .sum(dim=-1)
            .permute(2, 0, 1)
        )

        return cross_entropy_tensor

    def estimate_cross_entropy_loss(
        self,
        completion_ids,
        full_input_ids,
        prompt_len: int,
        importance_weights,
        judge_scores,
        prompt: str = "",
        fwd_batch_size: int = 128,
        low_vram_cache: bool = False,
        steering_params_arr: List[dict] = None,
        proposal_idx_switch_arr: List[int] = None,
        proposal_bias_arr: List[float] = None,
    ):
        assert prompt != ""

        self.model.eval()
        # Match the context seen during generation: attend to every prompt token and to
        # every completion token up to and including the first EOS. Do NOT mask by
        # `ids != pad_token_id`: pad defaults to EOS (e.g. Llama-3.1's <|eot_id|>), which
        # also occurs inside the chat-template prompt, so that would hide prompt tokens.
        completion_part = full_input_ids[:, prompt_len:]
        after_first_eos = self._after_first_stop(completion_part)
        full_attention_mask = torch.ones_like(full_input_ids)
        full_attention_mask[:, prompt_len:] = (~after_first_eos).long()
        model_input = dict(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            output_hidden_states=False,
            use_cache=False,
        )

        custom_print("Running CEM!")
        custom_print(f"steering_params_arr: {steering_params_arr}")
        custom_print(f"proposal_idx_switch_arr: {proposal_idx_switch_arr}")
        custom_print(f"proposal_bias_arr: {proposal_bias_arr}")

        custom_print("Computing base logprobs...")
        with torch.no_grad():
            base_logprobs = self._model_forward_wrapper(**model_input)
        custom_print("Done.")

        custom_print(
            "Computing proposal_logprobs with various steering coefficients..."
        )
        proposal_logprobs_arr = []
        for steering_params in tqdm(steering_params_arr):
            with torch.no_grad(), self.proposal_context_manager(**steering_params):
                _proposal_logprobs = self._model_forward_wrapper(**model_input)
                proposal_logprobs_arr.append(_proposal_logprobs)
        custom_print("Done.")

        custom_print("Computing cross entropy tensor...")
        start_idx = prompt_len - 1
        base_logprobs = base_logprobs[None, :, start_idx:]
        proposal_logprobs = torch.stack(proposal_logprobs_arr)[:, :, start_idx:]

        num_batches = 5 * math.ceil(base_logprobs.shape[1] / self.args.fwd_batch_size)
        chunked_base_logprobs = torch.chunk(base_logprobs, chunks=num_batches, dim=1)
        chunked_proposal_logprobs = torch.chunk(
            proposal_logprobs, chunks=num_batches, dim=1
        )
        chunked_full_input_ids = torch.chunk(full_input_ids, chunks=num_batches, dim=0)
        chunked_importance_weights = torch.chunk(
            torch.tensor(importance_weights), chunks=num_batches, dim=0
        )
        chunked_judge_scores = torch.chunk(
            torch.tensor(judge_scores), chunks=num_batches, dim=0
        )

        cross_entropy_tensor = 0.0
        zero_judge_batches = 0
        for (
            batch_base_logprobs,
            batch_proposal_logprobs,
            batch_full_input_ids,
            batch_judge_scores,
            batch_importance_weights,
        ) in zip(
            chunked_base_logprobs,
            chunked_proposal_logprobs,
            chunked_full_input_ids,
            chunked_judge_scores,
            chunked_importance_weights,
        ):
            if batch_judge_scores.mean().item() == 0.0:
                custom_print("Skipping batch with all zero judge scores.")
                zero_judge_batches += 1
                continue

            cross_entropy_tensor += self._compute_cross_entropy_tensor(
                batch_base_logprobs,
                batch_proposal_logprobs,
                batch_full_input_ids,
                prompt_len,
                batch_importance_weights,
                batch_judge_scores,
                steering_params_arr,
                proposal_idx_switch_arr,
                proposal_bias_arr,
            )

        custom_print("Done.")

        if zero_judge_batches == len(chunked_judge_scores):
            custom_print("All batches had zero judge scores. Returning zero tensor.")
            return 0

        return cross_entropy_tensor
