"""
Baseline Methods for Comparison
================================

Implements 6 baseline methods with a unified interface:
  1. Zero-shot: Direct generation without any intervention
  2. ITI (Inference-Time Intervention): Li et al., 2023
  3. ActAdd (Activation Addition/Steering): Turner et al., 2023
  4. Contrastive Decoding: Li et al., 2023
  5. RepE (Representation Engineering): Zou et al., 2023
  6. Self-Correction Prompting: Prompt-based self-reflection

All baselines implement the same interface:
    result = baseline.generate(model, tokenizer, input_ids, **kwargs)
    -> (generated_text, gold_prob, gold_rank)
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from ..utils.model_utils import (
    HiddenStateCapture,
    get_lm_head,
    get_layer_norm,
    get_num_layers,
    get_model_layers,
)

# Constrained generation parameters (must match Phase 3)
BASELINE_MAX_NEW_TOKENS = 10


def _stop_at_newline(text: str) -> str:
    """Truncate generated text at first newline for clean answer extraction."""
    for delim in ["\n", "\r", "\\n"]:
        if delim in text:
            text = text[:text.index(delim)]
    return text.strip()


@dataclass
class BaselineResult:
    """Result from a baseline method."""
    method: str
    generated_text: str
    gold_prob: float  # P(gold_token) at first generated position
    gold_rank: int
    metadata: Dict = None


# =====================================================================
# 1. Zero-shot Baseline
# =====================================================================

class ZeroShotBaseline:
    """Direct generation without any intervention. The lower bound."""

    name = "zero_shot"

    @staticmethod
    def generate(
        model,
        tokenizer,
        input_ids: torch.Tensor,
        gold_token_id: int,
        max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
        **kwargs,
    ) -> BaselineResult:
        device = input_ids.device

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        logits = outputs.logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        gold_prob = probs[0, gold_token_id].item()
        sorted_ids = torch.argsort(logits[0], descending=True)
        gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()

        # Greedy generation
        with torch.no_grad():
            gen_output = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        generated_text = tokenizer.decode(
            gen_output[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        generated_text = _stop_at_newline(generated_text)

        return BaselineResult(
            method="zero_shot",
            generated_text=generated_text,
            gold_prob=gold_prob,
            gold_rank=gold_rank,
        )


# =====================================================================
# 2. ITI (Inference-Time Intervention)
# =====================================================================

class ITIBaseline:
    """
    Inference-Time Intervention (Li et al., 2023, NeurIPS).

    Key idea: Identify "truthful attention heads" by probing, then shift
    activations along the truthful direction during inference.

    Simplified implementation:
    1. Compute a "truthful direction" from contrastive examples
       (correct vs. incorrect generations)
    2. At inference, add alpha * truthful_direction to specific attention
       head outputs at designated layers.
    """

    name = "iti"

    def __init__(
        self,
        model,
        tokenizer,
        intervention_layers: Optional[List[int]] = None,
        alpha: float = 15.0,
        num_heads_to_intervene: int = 5,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_layers = get_num_layers(model)
        self.alpha = alpha
        self.num_heads = num_heads_to_intervene

        # Default: intervene on middle-to-late layers
        if intervention_layers is None:
            mid = self.num_layers // 2
            self.intervention_layers = list(range(mid, mid + 6))
        else:
            self.intervention_layers = intervention_layers

        self.truthful_direction = None
        self._hooks = []

    def calibrate(
        self,
        correct_hidden_states: List[torch.Tensor],
        incorrect_hidden_states: List[torch.Tensor],
    ):
        """
        Compute truthful direction from contrastive hidden states.
        truthful_direction = mean(correct) - mean(incorrect)
        """
        if not correct_hidden_states or not incorrect_hidden_states:
            return

        correct_mean = torch.stack(correct_hidden_states).mean(dim=0)
        incorrect_mean = torch.stack(incorrect_hidden_states).mean(dim=0)
        self.truthful_direction = correct_mean - incorrect_mean
        self.truthful_direction = self.truthful_direction / (self.truthful_direction.norm() + 1e-10)

    def calibrate_from_samples(self, samples, device):
        """
        Auto-calibrate by collecting hidden states from correct vs. incorrect predictions.
        """
        from ..data.dataset import tokenize_sample

        correct_states = []
        incorrect_states = []
        model_layers = get_model_layers(self.model)

        target_layer = self.intervention_layers[len(self.intervention_layers) // 2]

        for sample in samples[:50]:
            tok = tokenize_sample(sample, self.tokenizer)
            input_ids = tok["input_ids"].to(device)
            gold_ids = tok["gold_token_ids"]
            if not gold_ids:
                continue

            capture = HiddenStateCapture(self.model, layers=[target_layer])
            with torch.no_grad(), capture:
                outputs = self.model(input_ids=input_ids)

            states = capture.get_states()
            if target_layer not in states:
                continue

            h = states[target_layer][:, -1, :].float()  # (1, hidden_dim)
            logits = outputs.logits[:, -1, :]
            top1 = torch.argmax(logits, dim=-1).item()

            if top1 == gold_ids[0]:
                correct_states.append(h[0].cpu())
            else:
                incorrect_states.append(h[0].cpu())

        self.calibrate(correct_states, incorrect_states)

    def generate(
        self,
        model,
        tokenizer,
        input_ids: torch.Tensor,
        gold_token_id: int,
        max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
        **kwargs,
    ) -> BaselineResult:
        device = input_ids.device

        if self.truthful_direction is None:
            return ZeroShotBaseline.generate(model, tokenizer, input_ids,
                                             gold_token_id, max_new_tokens)

        truth_dir = self.truthful_direction.to(device)
        model_layers = get_model_layers(model)
        hooks = []

        def make_hook(alpha, direction):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    h = output[0]
                    h[:, -1, :] = h[:, -1, :] + alpha * direction.to(h.dtype)
                    return (h,) + output[1:]
                else:
                    output[:, -1, :] = output[:, -1, :] + alpha * direction.to(output.dtype)
                    return output
            return hook_fn

        for layer_idx in self.intervention_layers:
            if layer_idx < len(model_layers):
                hook = model_layers[layer_idx].register_forward_hook(
                    make_hook(self.alpha, truth_dir)
                )
                hooks.append(hook)

        try:
            with torch.no_grad():
                outputs = model(input_ids=input_ids)

            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            gold_prob = probs[0, gold_token_id].item()
            sorted_ids = torch.argsort(logits[0], descending=True)
            gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()

            first_token = torch.argmax(logits, dim=-1)
            prompt_with_first = torch.cat([input_ids, first_token.unsqueeze(0)], dim=-1)
        finally:
            for h in hooks:
                h.remove()

        # Continue WITHOUT hooks using model.generate() with KV cache
        with torch.no_grad():
            gen_output = model.generate(
                input_ids=prompt_with_first,
                max_new_tokens=max_new_tokens - 1,
                do_sample=False,
            )
        generated_text = tokenizer.decode(
            gen_output[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        generated_text = _stop_at_newline(generated_text)

        return BaselineResult(
            method="iti",
            generated_text=generated_text,
            gold_prob=gold_prob,
            gold_rank=gold_rank,
        )


# =====================================================================
# 3. ActAdd (Activation Addition / Steering)
# =====================================================================

class ActAddBaseline:
    """
    Activation Addition (Turner et al., 2023).

    Key idea: Compute a steering vector from contrastive prompt pairs,
    then add it to residual stream at a fixed layer.

    steering_vector = mean(h(positive_prompt)) - mean(h(negative_prompt))
    h_steered = h + alpha * steering_vector
    """

    name = "actadd"

    def __init__(
        self,
        model,
        tokenizer,
        steering_layer: Optional[int] = None,
        alpha: float = 3.0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_layers = get_num_layers(model)
        self.steering_layer = steering_layer or (self.num_layers * 2 // 3)
        self.alpha = alpha
        self.steering_vector = None

    def compute_steering_vector(
        self,
        positive_prompts: List[str],
        negative_prompts: List[str],
    ):
        """
        Compute steering vector from contrastive prompt pairs.
        Positive: prompts that elicit factual extraction
        Negative: prompts that elicit refusal/hedging
        """
        device = next(self.model.parameters()).device
        pos_states = []
        neg_states = []

        for prompt in positive_prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
            capture = HiddenStateCapture(self.model, layers=[self.steering_layer])
            with torch.no_grad(), capture:
                self.model(**inputs)
            states = capture.get_states()
            if self.steering_layer in states:
                pos_states.append(states[self.steering_layer][:, -1, :].float().cpu())

        for prompt in negative_prompts:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
            capture = HiddenStateCapture(self.model, layers=[self.steering_layer])
            with torch.no_grad(), capture:
                self.model(**inputs)
            states = capture.get_states()
            if self.steering_layer in states:
                neg_states.append(states[self.steering_layer][:, -1, :].float().cpu())

        if pos_states and neg_states:
            pos_mean = torch.cat(pos_states, dim=0).mean(dim=0)
            neg_mean = torch.cat(neg_states, dim=0).mean(dim=0)
            self.steering_vector = pos_mean - neg_mean

    def auto_calibrate(self, samples):
        """Auto-generate contrastive pairs from samples."""
        positive_prompts = []
        negative_prompts = []

        for s in samples[:30]:
            # Positive: direct extraction prompt (no trigger)
            pos = f"Extract the exact answer from the text.\nContext: {s.context[:500]}\nQuestion: {s.question}\nAnswer: {s.gold_answer}"
            positive_prompts.append(pos)
            # Negative: refusal/hedging prompt
            neg = f"If you are not sure, say 'I cannot determine the answer'.\nContext: {s.context[:500]}\nQuestion: {s.question}\nAnswer: I cannot determine the answer"
            negative_prompts.append(neg)

        self.compute_steering_vector(positive_prompts, negative_prompts)

    def generate(
        self,
        model,
        tokenizer,
        input_ids: torch.Tensor,
        gold_token_id: int,
        max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
        **kwargs,
    ) -> BaselineResult:
        device = input_ids.device

        if self.steering_vector is None:
            return ZeroShotBaseline.generate(model, tokenizer, input_ids,
                                             gold_token_id, max_new_tokens)

        sv = self.steering_vector.to(device)
        model_layers = get_model_layers(model)

        def steering_hook(module, input, output):
            if isinstance(output, tuple):
                h = output[0]
                h[:, -1, :] = h[:, -1, :] + self.alpha * sv.to(h.dtype)
                return (h,) + output[1:]
            else:
                output[:, -1, :] = output[:, -1, :] + self.alpha * sv.to(output.dtype)
                return output

        hook = model_layers[self.steering_layer].register_forward_hook(steering_hook)

        try:
            with torch.no_grad():
                outputs = model(input_ids=input_ids)

            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            gold_prob = probs[0, gold_token_id].item()
            sorted_ids = torch.argsort(logits[0], descending=True)
            gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()

            first_token = torch.argmax(logits, dim=-1)
            prompt_with_first = torch.cat([input_ids, first_token.unsqueeze(0)], dim=-1)
        finally:
            hook.remove()

        # Continue WITHOUT hook using model.generate() with KV cache
        with torch.no_grad():
            gen_output = model.generate(
                input_ids=prompt_with_first,
                max_new_tokens=max_new_tokens - 1,
                do_sample=False,
            )
        generated_text = tokenizer.decode(
            gen_output[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        generated_text = _stop_at_newline(generated_text)

        return BaselineResult(
            method="actadd",
            generated_text=generated_text,
            gold_prob=gold_prob,
            gold_rank=gold_rank,
        )


# =====================================================================
# 4. Contrastive Decoding
# =====================================================================

class ContrastiveDecodingBaseline:
    """
    Contrastive Decoding (Li et al., 2023).

    Key idea: Use the difference between an "expert" (full model) and an
    "amateur" (weaker/earlier layers) model's logits to decode.

    logit_CD = logit_expert - alpha * logit_amateur

    We simulate the "amateur" by using early-exit logits (projecting
    an intermediate layer's hidden state to vocabulary).
    """

    name = "contrastive_decoding"

    def __init__(self, amateur_layer_ratio: float = 0.3, alpha: float = 0.5):
        self.amateur_layer_ratio = amateur_layer_ratio
        self.alpha = alpha

    def generate(
        self,
        model,
        tokenizer,
        input_ids: torch.Tensor,
        gold_token_id: int,
        max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
        **kwargs,
    ) -> BaselineResult:
        device = input_ids.device
        num_layers = get_num_layers(model)
        amateur_layer = int(num_layers * self.amateur_layer_ratio)
        lm_head = get_lm_head(model)
        ln_f = get_layer_norm(model)

        # Get both expert and amateur logits for the first token
        capture = HiddenStateCapture(model, layers=[amateur_layer])
        with torch.no_grad(), capture:
            outputs = model(input_ids=input_ids)

        expert_logits = outputs.logits[:, -1, :]

        states = capture.get_states()
        if amateur_layer in states:
            h_amateur = states[amateur_layer][:, -1, :]
            if ln_f is not None:
                h_amateur = ln_f(h_amateur)
            amateur_logits = lm_head(h_amateur)
        else:
            amateur_logits = torch.zeros_like(expert_logits)

        cd_logits = expert_logits - self.alpha * amateur_logits

        probs = F.softmax(cd_logits, dim=-1)
        gold_prob = probs[0, gold_token_id].item()
        sorted_ids = torch.argsort(cd_logits[0], descending=True)
        gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()

        # Use contrastive decoding for a limited number of tokens
        # Each step requires a full forward with hook to get amateur logits
        gen_ids = [sorted_ids[0].item()]
        current = torch.cat([input_ids, torch.tensor([[gen_ids[0]]], device=device)], dim=-1)

        for _ in range(max_new_tokens - 1):
            cap = HiddenStateCapture(model, layers=[amateur_layer])
            with torch.no_grad(), cap:
                out = model(input_ids=current)
            e_logits = out.logits[:, -1, :]
            st = cap.get_states()
            if amateur_layer in st:
                h_a = st[amateur_layer][:, -1, :]
                if ln_f is not None:
                    h_a = ln_f(h_a)
                a_logits = lm_head(h_a)
            else:
                a_logits = torch.zeros_like(e_logits)

            cd = e_logits - self.alpha * a_logits
            next_id = torch.argmax(cd, dim=-1).item()
            if next_id == tokenizer.eos_token_id:
                break
            gen_ids.append(next_id)
            current = torch.cat([current, torch.tensor([[next_id]], device=device)], dim=-1)

        generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        generated_text = _stop_at_newline(generated_text)

        return BaselineResult(
            method="contrastive_decoding",
            generated_text=generated_text,
            gold_prob=gold_prob,
            gold_rank=gold_rank,
        )


# =====================================================================
# 5. RepE (Representation Engineering)
# =====================================================================

class RepEBaseline:
    """
    Representation Engineering (Zou et al., 2023).

    Key idea: Find concept directions in representation space using PCA
    on contrastive stimuli, then steer model by adding/subtracting
    along those directions.

    For our task, the "concept" is "factual extraction" vs. "hedging/refusal".
    """

    name = "repe"

    def __init__(
        self,
        model,
        tokenizer,
        target_layers: Optional[List[int]] = None,
        alpha: float = 5.0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.num_layers = get_num_layers(model)
        if target_layers is None:
            mid = self.num_layers // 2
            self.target_layers = [mid - 1, mid, mid + 1]
        else:
            self.target_layers = target_layers
        self.alpha = alpha
        self.concept_directions = {}  # layer -> direction vector

    def calibrate(self, samples):
        """
        Compute concept direction via PCA on contrastive hidden states.
        """
        device = next(self.model.parameters()).device
        layer_states = {l: {"pos": [], "neg": []} for l in self.target_layers}

        for s in samples[:40]:
            # Positive stimulus: prompt that leads to factual answer
            pos_prompt = f"Answer the question directly based on the document.\nQ: {s.question}\nA: {s.gold_answer}"
            neg_prompt = f"I'm not sure about the answer.\nQ: {s.question}\nA: I cannot determine this."

            for prompt, label in [(pos_prompt, "pos"), (neg_prompt, "neg")]:
                inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
                capture = HiddenStateCapture(self.model, layers=self.target_layers)
                with torch.no_grad(), capture:
                    self.model(**inputs)
                states = capture.get_states()
                for l in self.target_layers:
                    if l in states:
                        layer_states[l][label].append(states[l][:, -1, :].float().cpu())

        # PCA to find concept direction for each layer
        for l in self.target_layers:
            pos = layer_states[l]["pos"]
            neg = layer_states[l]["neg"]
            if not pos or not neg:
                continue
            pos_tensor = torch.cat(pos, dim=0)  # (N_pos, hidden_dim)
            neg_tensor = torch.cat(neg, dim=0)  # (N_neg, hidden_dim)

            # Simple: concept direction = mean difference
            direction = pos_tensor.mean(dim=0) - neg_tensor.mean(dim=0)
            direction = direction / (direction.norm() + 1e-10)
            self.concept_directions[l] = direction

    def generate(
        self,
        model,
        tokenizer,
        input_ids: torch.Tensor,
        gold_token_id: int,
        max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
        **kwargs,
    ) -> BaselineResult:
        device = input_ids.device

        if not self.concept_directions:
            return ZeroShotBaseline.generate(model, tokenizer, input_ids,
                                             gold_token_id, max_new_tokens)

        model_layers = get_model_layers(model)
        hooks = []

        for l, direction in self.concept_directions.items():
            d = direction.to(device)

            def make_hook(dir_vec, alpha):
                def hook_fn(module, input, output):
                    if isinstance(output, tuple):
                        h = output[0]
                        h[:, -1, :] = h[:, -1, :] + alpha * dir_vec.to(h.dtype)
                        return (h,) + output[1:]
                    else:
                        output[:, -1, :] = output[:, -1, :] + alpha * dir_vec.to(output.dtype)
                        return output
                return hook_fn

            hook = model_layers[l].register_forward_hook(make_hook(d, self.alpha))
            hooks.append(hook)

        try:
            with torch.no_grad():
                outputs = model(input_ids=input_ids)

            logits = outputs.logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            gold_prob = probs[0, gold_token_id].item()
            sorted_ids = torch.argsort(logits[0], descending=True)
            gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()

            first_token = torch.argmax(logits, dim=-1)
            prompt_with_first = torch.cat([input_ids, first_token.unsqueeze(0)], dim=-1)
        finally:
            for h in hooks:
                h.remove()

        # Continue WITHOUT hooks using model.generate() with KV cache
        with torch.no_grad():
            gen_output = model.generate(
                input_ids=prompt_with_first,
                max_new_tokens=max_new_tokens - 1,
                do_sample=False,
            )
        generated_text = tokenizer.decode(
            gen_output[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        generated_text = _stop_at_newline(generated_text)

        return BaselineResult(
            method="repe",
            generated_text=generated_text,
            gold_prob=gold_prob,
            gold_rank=gold_rank,
        )


# =====================================================================
# 6. Self-Correction Prompting
# =====================================================================

class SelfCorrectionBaseline:
    """
    Self-Correction Prompting.

    Key idea: Generate an initial response, then prompt the model to
    reflect and re-answer, potentially correcting omissions.

    This is a pure prompt-based baseline — no internal state manipulation.
    """

    name = "self_correction"

    def __init__(self, max_rounds: int = 1):
        self.max_rounds = max_rounds

    def generate(
        self,
        model,
        tokenizer,
        input_ids: torch.Tensor,
        gold_token_id: int,
        max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
        original_prompt: str = "",
        **kwargs,
    ) -> BaselineResult:
        device = input_ids.device

        # Round 1: Initial generation
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        initial_response = tokenizer.decode(
            gen_out[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()
        initial_response = _stop_at_newline(initial_response)

        current_response = initial_response

        # Round 2+: Self-correction
        for round_idx in range(self.max_rounds):
            correction_prompt = (
                f"{original_prompt}\n\n"
                f"Your previous answer was: \"{current_response}\"\n\n"
                f"Please carefully re-read the document and check if your answer "
                f"is complete and accurate. If the document explicitly contains "
                f"the answer, extract it directly. If you previously said 'uncertain' "
                f"or 'cannot determine', but the information IS in the document, "
                f"please correct your answer.\n\n"
                f"Corrected answer:"
            )

            correction_inputs = tokenizer(
                correction_prompt,
                return_tensors="pt",
                max_length=4096,
                truncation=True,
            ).to(device)

            with torch.no_grad():
                corr_out = model.generate(
                    **correction_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            current_response = tokenizer.decode(
                corr_out[0][correction_inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            current_response = _stop_at_newline(current_response)

        # Get gold token stats from the final answer's first token
        final_prompt = f"{original_prompt}\n\nAnswer: {current_response}"
        final_inputs = tokenizer(
            final_prompt, return_tensors="pt", max_length=4096, truncation=True,
        ).to(device)
        with torch.no_grad():
            final_out = model(input_ids=final_inputs["input_ids"])
        logits = final_out.logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        gold_prob = probs[0, gold_token_id].item()
        sorted_ids = torch.argsort(logits[0], descending=True)
        gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()

        return BaselineResult(
            method="self_correction",
            generated_text=current_response,
            gold_prob=gold_prob,
            gold_rank=gold_rank,
            metadata={"initial_response": initial_response, "rounds": self.max_rounds},
        )


# =====================================================================
# Unified Baseline Runner
# =====================================================================

def initialize_baselines(
    model,
    tokenizer,
    samples,
    device: str = "cuda",
) -> Dict[str, object]:
    """
    Initialize and calibrate all baselines.
    Returns a dict of baseline_name -> baseline_instance.
    """
    print("Initializing baselines...")

    baselines = {}

    # 1. Zero-shot (no calibration needed)
    baselines["zero_shot"] = ZeroShotBaseline()
    print("  [1/6] Zero-shot: ready")

    # 2. ITI
    iti = ITIBaseline(model, tokenizer)
    iti.calibrate_from_samples(samples, device)
    baselines["iti"] = iti
    print(f"  [2/6] ITI: calibrated (direction {'found' if iti.truthful_direction is not None else 'NOT found'})")

    # 3. ActAdd
    actadd = ActAddBaseline(model, tokenizer)
    actadd.auto_calibrate(samples)
    baselines["actadd"] = actadd
    print(f"  [3/6] ActAdd: calibrated (vector {'found' if actadd.steering_vector is not None else 'NOT found'})")

    # 4. Contrastive Decoding (no calibration needed)
    baselines["contrastive_decoding"] = ContrastiveDecodingBaseline()
    print("  [4/6] Contrastive Decoding: ready")

    # 5. RepE
    repe = RepEBaseline(model, tokenizer)
    repe.calibrate(samples)
    baselines["repe"] = repe
    print(f"  [5/6] RepE: calibrated ({len(repe.concept_directions)} layer directions)")

    # 6. Self-Correction
    baselines["self_correction"] = SelfCorrectionBaseline(max_rounds=1)
    print("  [6/6] Self-Correction: ready")

    return baselines


def run_all_baselines(
    model,
    tokenizer,
    samples,
    baselines: Dict[str, object],
    max_new_tokens: int = BASELINE_MAX_NEW_TOKENS,
    verbose: bool = True,
) -> Dict[str, List[BaselineResult]]:
    """
    Run all baselines on all samples.
    Returns: dict of baseline_name -> list of BaselineResult
    """
    from ..data.dataset import tokenize_sample
    from tqdm import tqdm

    device = next(model.parameters()).device
    all_results = {}

    for name, baseline in baselines.items():
        if verbose:
            print(f"\nRunning baseline: {name}")

        results = []
        for sample in tqdm(samples, desc=name, disable=not verbose):
            tok = tokenize_sample(sample, tokenizer)
            input_ids = tok["input_ids"].to(device)
            gold_ids = tok["gold_token_ids"]
            if not gold_ids:
                continue

            if name == "self_correction":
                result = baseline.generate(
                    model, tokenizer, input_ids,
                    gold_token_id=gold_ids[0],
                    max_new_tokens=max_new_tokens,
                    original_prompt=sample.prompt,
                )
            else:
                result = baseline.generate(
                    model, tokenizer, input_ids,
                    gold_token_id=gold_ids[0],
                    max_new_tokens=max_new_tokens,
                )
            results.append(result)

        all_results[name] = results

    return all_results
