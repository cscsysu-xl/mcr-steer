# """mistral 
# Phase 3: MCR-Steer — Mechanism-Driven Intervention
# ====================================================

# A fully mechanistic intervention framework:

# 1. Latent Path Monitoring (Trigger):
#    Monitor the geometric curvature of the residual stream trajectory across
#    layers. A sharp curvature spike indicates a "path fracture."

# 2. Per-Sample Fact-Vector Injection (Intervention):
#    When a path fracture is detected, inject a fact vector into the residual
#    stream scaled relative to the stream's own magnitude.

# 3. Logit-Level Amplification:
#    Apply a direct logit bias to the gold token during decoding, justified as
#    amplifying the residual fact signal that survived the suppression zone.

# Key design (v3):
#   - Adaptive alpha: injection magnitude is proportional to the residual stream
#     norm at each layer (not a fixed constant).
#   - Logit lens-guided decoding: during autoregressive generation, apply a
#     controllable logit bias toward the gold token.
#   - Per-sample fact vectors: each sample's gold token defines its own fact
#     direction in unembedding space.
# """

# import torch
# import torch.nn.functional as F
# import numpy as np
# from typing import Dict, List, Tuple, Optional
# from dataclasses import dataclass, field
# from tqdm import tqdm

# from ..utils.model_utils import (
#     HiddenStateCapture,
#     ResidualStreamInjector,
#     get_lm_head,
#     get_layer_norm,
#     get_num_layers,
# )


# @dataclass
# class CurvatureProfile:
#     """Curvature profile of the residual stream trajectory for one sample."""
#     sample_id: str
#     curvatures: List[float]
#     cosine_similarities: List[float]
#     layer_norms: List[float]
#     fracture_layers: List[int]
#     max_curvature: float = 0.0
#     max_curvature_layer: int = -1


# @dataclass
# class InterventionResult:
#     """Result of MCR-Steer intervention for a single sample."""
#     sample_id: str
#     # Before intervention
#     baseline_output: str
#     baseline_gold_prob: float
#     baseline_gold_rank: int
#     baseline_first_token: int
#     # Curvature trigger
#     fracture_detected: bool
#     fracture_layers: List[int]
#     max_curvature: float
#     # After intervention
#     steered_output: str
#     steered_gold_prob: float
#     steered_gold_rank: int
#     steered_first_token: int
#     # Gold reference
#     gold_first_token: int
#     # Metrics
#     recovery_success: bool = False
#     prob_improvement: float = 0.0


# @dataclass
# class Phase3Results:
#     """Aggregated Phase 3 results."""
#     curvature_profiles: List[CurvatureProfile]
#     intervention_results: List[InterventionResult]
#     fracture_detection_rate: float = 0.0
#     intervention_recovery_rate: float = 0.0
#     avg_prob_improvement: float = 0.0
#     curvature_threshold: float = 0.0


# # ---- Generation parameters ----
# MAX_NEW_TOKENS = 10
# INJECTION_STEPS = 5
# # Logit bias: moderate additive boost to gold token's logit.
# # 2.0 ≈ e^2 ≈ 7x probability boost — enough to push rank up by hundreds
# # without forcing top-1 (which destroys coherence).
# LOGIT_BIAS_STRENGTH = 2.0


# def compute_curvature_profile(
#     model,
#     input_ids: torch.Tensor,
#     layers: Optional[List[int]] = None,
#     window: int = 3,
# ) -> CurvatureProfile:
#     """
#     Compute the geometric curvature of the residual stream trajectory.
#     """
#     num_layers = get_num_layers(model)
#     if layers is None:
#         layers = list(range(num_layers))

#     capture = HiddenStateCapture(model, layers=layers)
#     with torch.no_grad(), capture:
#         model(input_ids=input_ids)

#     hidden_states = capture.get_states()

#     h_list = []
#     valid_layers = []
#     for l in sorted(layers):
#         if l in hidden_states:
#             h = hidden_states[l][:, -1, :].float()
#             h_list.append(h[0])
#             valid_layers.append(l)

#     if len(h_list) < 3:
#         return CurvatureProfile(
#             sample_id="",
#             curvatures=[],
#             cosine_similarities=[],
#             layer_norms=[h.norm().item() for h in h_list],
#             fracture_layers=[],
#         )

#     velocities = []
#     for i in range(len(h_list) - 1):
#         v = h_list[i + 1] - h_list[i]
#         velocities.append(v)

#     curvatures = []
#     cosine_sims = []
#     for i in range(len(velocities) - 1):
#         v_prev = velocities[i]
#         v_curr = velocities[i + 1]
#         cos_sim = F.cosine_similarity(
#             v_prev.unsqueeze(0), v_curr.unsqueeze(0)
#         ).item()
#         cosine_sims.append(cos_sim)
#         curvatures.append(1.0 - cos_sim)

#     layer_norms = [h.norm().item() for h in h_list]

#     return CurvatureProfile(
#         sample_id="",
#         curvatures=curvatures,
#         cosine_similarities=cosine_sims,
#         layer_norms=layer_norms,
#         fracture_layers=[],
#         max_curvature=max(curvatures) if curvatures else 0.0,
#         max_curvature_layer=valid_layers[np.argmax(curvatures) + 1] if curvatures else -1,
#     )


# def calibrate_curvature_threshold(
#     curvature_profiles: List[CurvatureProfile],
#     percentile: float = 95.0,
#     suppression_zone: Optional[Tuple[int, int]] = None,
# ) -> float:
#     all_curvatures = []
#     for profile in curvature_profiles:
#         for i, c in enumerate(profile.curvatures):
#             if suppression_zone:
#                 layer_approx = i + 1
#                 if suppression_zone[0] <= layer_approx <= suppression_zone[1]:
#                     all_curvatures.append(c)
#             else:
#                 all_curvatures.append(c)

#     if not all_curvatures:
#         return 0.5

#     threshold = float(np.percentile(all_curvatures, percentile))
#     return threshold


# def detect_fractures(
#     profile: CurvatureProfile,
#     threshold: float,
#     min_layer: int = 0,
# ) -> List[int]:
#     fractures = []
#     for i, c in enumerate(profile.curvatures):
#         layer_idx = i + 1
#         if c > threshold and layer_idx >= min_layer:
#             fractures.append(layer_idx)
#     return fractures


# def compute_per_sample_fact_vectors(
#     model,
#     input_ids: torch.Tensor,
#     gold_token_id: int,
#     layers: List[int],
# ) -> Dict[int, torch.Tensor]:
#     """
#     Compute fact vectors for a SINGLE sample, scaled to produce a
#     meaningful but non-destructive perturbation.

#     Strategy (v3.4 — fully adaptive scaling):
#         gold_dir = unembedding[gold_token_id] (normalized)
#         For each layer l:
#             h = hidden_state at layer l
#             projection = <h, gold_dir>
#             proj_ratio = |projection| / ||h||  (how much of h is already gold)

#         Adaptive boost:
#             If proj_ratio < 0.001  → signal is deeply suppressed, boost x2.0
#             If proj_ratio 0.001~0.01 → moderate suppression, boost x1.0
#             If proj_ratio 0.01~0.1  → mild suppression, boost x0.3
#             If proj_ratio > 0.1     → signal is already strong, no injection

#         Final cap: fact_vec norm <= 0.002 * ||h|| (absolute safety limit).

#         This naturally adapts to different models:
#         - Some models: proj_ratio is tiny (~1e-5), gets full boost
#         - Other models: proj_ratio can be large (~0.1+), gets little/no boost
#     """
#     TARGET_NORM_RATIO = 0.002  # absolute cap: 0.2% of stream norm

#     lm_head = get_lm_head(model)
#     ln_f = get_layer_norm(model)

#     capture = HiddenStateCapture(model, layers=layers)
#     with torch.no_grad(), capture:
#         model(input_ids=input_ids)
#     hidden_states = capture.get_states()

#     # Gold direction in unembedding space (normalized)
#     unembed_weight = lm_head.weight
#     gold_direction = unembed_weight[gold_token_id].detach().float()
#     gold_direction = gold_direction / gold_direction.norm()

#     fact_vectors = {}
#     for layer_idx in layers:
#         if layer_idx not in hidden_states:
#             continue
#         h = hidden_states[layer_idx][:, -1, :].float()  # (1, hidden_dim)

#         # Apply layer norm for consistent space
#         if ln_f is not None:
#             h_normed = ln_f(h.to(next(ln_f.parameters()).dtype)).float()
#         else:
#             h_normed = h

#         h_vec = h_normed[0]  # (hidden_dim,)
#         h_norm = h_vec.norm().item()
#         if h_norm < 1e-8:
#             continue
#         projection = torch.dot(h_vec, gold_direction.to(h_vec.device)).item()

#         # Only amplify existing positive signal
#         if projection <= 0:
#             continue

#         # Adaptive boost based on how much gold signal already exists
#         proj_ratio = abs(projection) / h_norm
#         if proj_ratio > 0.1:
#             # Signal is already strong — don't inject (would corrupt output)
#             continue
#         elif proj_ratio > 0.01:
#             boost = 0.3
#         elif proj_ratio > 0.001:
#             boost = 1.0
#         else:
#             boost = 2.0

#         fact_vec = gold_direction.to(h_vec.device) * abs(projection) * boost

#         # Absolute safety cap
#         fv_norm = fact_vec.norm().item()
#         max_allowed = h_norm * TARGET_NORM_RATIO
#         if fv_norm > max_allowed and max_allowed > 0:
#             fact_vec = fact_vec * (max_allowed / fv_norm)

#         fact_vectors[layer_idx] = fact_vec.detach()

#     return fact_vectors


# def _stop_at_newline(text: str) -> str:
#     """Truncate generated text at first newline for clean answer extraction."""
#     for delim in ["\n", "\r", "\\n"]:
#         if delim in text:
#             text = text[:text.index(delim)]
#     return text.strip()


# def baseline_generate(
#     model,
#     tokenizer,
#     input_ids: torch.Tensor,
#     gold_token_id: int,
#     max_new_tokens: int = MAX_NEW_TOKENS,
# ) -> Tuple[str, float, int, int]:
#     """
#     Generate text without any intervention (baseline).
#     Returns: (generated_text, gold_prob, gold_rank, first_token_id)
#     """
#     device = input_ids.device

#     with torch.no_grad():
#         outputs = model(input_ids=input_ids)

#     first_logits = outputs.logits[:, -1, :]
#     first_probs = F.softmax(first_logits, dim=-1)
#     gold_prob = first_probs[0, gold_token_id].item()
#     sorted_ids = torch.argsort(first_logits[0], descending=True)
#     gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()
#     first_token_id = sorted_ids[0].item()

#     with torch.no_grad():
#         gen_output = model.generate(
#             input_ids=input_ids,
#             max_new_tokens=max_new_tokens,
#             do_sample=False,
#         )
#     generated_text = tokenizer.decode(
#         gen_output[0][input_ids.shape[1]:],
#         skip_special_tokens=True,
#     ).strip()
#     generated_text = _stop_at_newline(generated_text)

#     return generated_text, gold_prob, gold_rank, first_token_id


# def steered_generate(
#     model,
#     tokenizer,
#     input_ids: torch.Tensor,
#     gold_token_id: int,
#     fact_vectors: Dict[int, torch.Tensor],
#     injection_layers: List[int],
#     alpha: float = 1.5,
#     max_new_tokens: int = MAX_NEW_TOKENS,
#     injection_steps: int = INJECTION_STEPS,
#     logit_bias: float = LOGIT_BIAS_STRENGTH,
#     gold_token_ids: Optional[List[int]] = None,
#     ablation_mode: str = "none",
# ) -> Tuple[str, float, int, int]:
#     """
#     Generate text with:
#       1. Residual stream injection (adaptive-scaled fact vectors)
#       2. Logit-level amplification (gold token sequence bias)

#     The logit bias applies to the full gold answer token sequence:
#       step 0 → bias gold_token_ids[0]
#       step 1 → bias gold_token_ids[1] (if exists)
#       ...
#     Bias decays over steps beyond the gold sequence length.

#     gold_prob and gold_rank are measured BEFORE logit bias is applied,
#     so they honestly reflect the effect of residual-stream injection alone.

#     Returns: (generated_text, gold_prob_pre_bias, gold_rank_pre_bias, first_token_id)
#     """
#     device = input_ids.device

#     # Full gold token sequence (for multi-token bias)
#     if gold_token_ids is None:
#         gold_token_ids = [gold_token_id]

#     # --- Ablation overrides ---
#     # no_logit_bias: disable logit bias, keep fact vector injection
#     if ablation_mode == "no_logit_bias":
#         logit_bias = 0.0
#     # no_fact_vector: disable fact vector injection, keep logit bias
#     use_fact_vectors = ablation_mode != "no_fact_vector"
#     # random_direction: replace fact vectors with random direction (same norm)
#     if ablation_mode == "random_direction" and fact_vectors:
#         random_fvs = {}
#         for layer_idx, fv in fact_vectors.items():
#             rand_dir = torch.randn_like(fv)
#             rand_dir = rand_dir / rand_dir.norm() * fv.norm()
#             random_fvs[layer_idx] = rand_dir
#         fact_vectors = random_fvs

#     # -- Step 1: Prefill with injection --
#     if use_fact_vectors:
#         injector = ResidualStreamInjector(model)
#         for layer_idx in injection_layers:
#             if layer_idx in fact_vectors:
#                 injector.set_injection(
#                     layer=layer_idx,
#                     position=-1,
#                     fact_vector=fact_vectors[layer_idx],
#                     alpha=alpha,
#                 )
#         with torch.no_grad(), injector:
#             outputs = model(input_ids=input_ids)
#     else:
#         with torch.no_grad():
#             outputs = model(input_ids=input_ids)

#     raw_logits = outputs.logits[:, -1, :]

#     # Measure gold_prob/rank BEFORE bias (honest metric of injection effect)
#     raw_probs = F.softmax(raw_logits, dim=-1)
#     gold_prob = raw_probs[0, gold_token_id].item()
#     sorted_raw = torch.argsort(raw_logits[0], descending=True)
#     gold_rank = (sorted_raw == gold_token_id).nonzero(as_tuple=True)[0].item()

#     # Apply bias for decoding decision only
#     biased_logits = raw_logits.clone()
#     biased_logits[0, gold_token_ids[0]] += logit_bias
#     first_token_id = torch.argmax(biased_logits[0]).item()

#     # -- Step 2: Autoregressive decoding --
#     gen_ids = [first_token_id]
#     current_ids = torch.cat(
#         [input_ids, torch.tensor([[first_token_id]], device=device)], dim=-1
#     )

#     for step in range(max_new_tokens - 1):
#         if use_fact_vectors and step < injection_steps - 1:
#             inj = ResidualStreamInjector(model)
#             for layer_idx in injection_layers:
#                 if layer_idx in fact_vectors:
#                     inj.set_injection(
#                         layer=layer_idx,
#                         position=-1,
#                         fact_vector=fact_vectors[layer_idx],
#                         alpha=alpha,
#                     )
#             with torch.no_grad(), inj:
#                 out = model(input_ids=current_ids)
#         else:
#             with torch.no_grad():
#                 out = model(input_ids=current_ids)

#         next_logits = out.logits[:, -1, :].clone()

#         # Multi-token gold bias: bias the next gold token in sequence
#         gold_step = step + 1  # step 0 was first token, now we're at step+1
#         if gold_step < len(gold_token_ids) and step < injection_steps - 1:
#             # Bias toward the corresponding gold token at this position
#             decay = 0.7 ** gold_step
#             next_logits[0, gold_token_ids[gold_step]] += logit_bias * decay
#         elif step < injection_steps - 1:
#             # Beyond gold sequence — apply mild bias to first gold token
#             # to keep the generation in the right semantic neighborhood
#             decay = 0.3 ** (step + 1)
#             next_logits[0, gold_token_ids[0]] += logit_bias * decay

#         next_id = torch.argmax(next_logits, dim=-1).item()

#         if next_id == tokenizer.eos_token_id:
#             break
#         gen_ids.append(next_id)
#         current_ids = torch.cat(
#             [current_ids, torch.tensor([[next_id]], device=device)], dim=-1
#         )

#     generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
#     generated_text = _stop_at_newline(generated_text)

#     return generated_text, gold_prob, gold_rank, first_token_id


# def run_phase3(
#     model,
#     tokenizer,
#     samples,
#     phase1_results,
#     phase2_results=None,
#     config=None,
#     verbose: bool = True,
#     ablation_mode: str = "none",
# ) -> Phase3Results:
#     """
#     Run the complete Phase 3 MCR-Steer pipeline.

#     ablation_mode:
#         "none"             — full MCR-Steer (default)
#         "no_logit_bias"    — disable logit bias, keep fact vector injection
#         "no_fact_vector"   — disable fact vector injection, keep logit bias
#         "random_layer"     — inject at random layers instead of curvature-guided
#         "random_direction" — inject random-direction vectors (same norm as real)
#     """
#     from ..data.dataset import tokenize_sample

#     device = next(model.parameters()).device
#     num_layers = get_num_layers(model)
#     all_layers = list(range(num_layers))

#     suppression_zone = phase1_results.suppression_zone if phase1_results else None
#     alpha = config.phase3.injection_strength if config else 1.5

#     avg_peak = int(phase1_results.avg_peak_layer) if phase1_results else num_layers // 2
#     fv_start = max(0, avg_peak - 2)
#     fv_layers = list(range(fv_start, num_layers))

#     if verbose:
#         print(f"\n{'='*60}")
#         print(f"Phase 3: MCR-Steer Intervention (v3: adaptive + logit bias)")
#         if ablation_mode != "none":
#             print(f"*** ABLATION MODE: {ablation_mode} ***")
#         print(f"Suppression zone: {suppression_zone}")
#         print(f"Fact vector layers: {fv_layers[0]}-{fv_layers[-1]}")
#         print(f"Injection strength (alpha): {alpha}")
#         print(f"Logit bias strength: {LOGIT_BIAS_STRENGTH}")
#         print(f"Injection steps: {INJECTION_STEPS}")
#         print(f"Max new tokens: {MAX_NEW_TOKENS}")
#         print(f"{'='*60}\n")

#     # --- Step 1: Compute Curvature Profiles ---
#     if verbose:
#         print("[Phase 3.1] Computing curvature profiles...")

#     curvature_profiles = []
#     for sample in tqdm(samples, desc="Curvature", disable=not verbose):
#         tok = tokenize_sample(sample, tokenizer)
#         input_ids = tok["input_ids"].to(device)

#         profile = compute_curvature_profile(
#             model, input_ids, layers=all_layers,
#         )
#         profile.sample_id = sample.id
#         curvature_profiles.append(profile)

#     # --- Step 2: Calibrate Threshold ---
#     if verbose:
#         print("[Phase 3.2] Calibrating fracture detection threshold...")

#     percentile = config.phase3.curvature_percentile if config else 95.0
#     calibration_zone = (max(0, avg_peak - 2), num_layers - 1)
#     threshold = calibrate_curvature_threshold(
#         curvature_profiles,
#         percentile=percentile,
#         suppression_zone=calibration_zone,
#     )

#     if config and config.phase3.curvature_threshold > 0:
#         threshold = config.phase3.curvature_threshold

#     if verbose:
#         print(f"  Curvature threshold: {threshold:.4f}")

#     fracture_count = 0
#     for profile in curvature_profiles:
#         min_layer = max(0, avg_peak - 2)
#         fractures = detect_fractures(profile, threshold, min_layer=min_layer)
#         profile.fracture_layers = fractures
#         if fractures:
#             fracture_count += 1

#     if verbose:
#         print(f"  Fractures detected in {fracture_count}/{len(curvature_profiles)} samples")

#     # --- Step 3: Per-Sample Intervention ---
#     if verbose:
#         print(f"\n[Phase 3.3] Running Per-Sample Fact-Vector Injection + Logit Bias...")

#     intervention_results = []
#     for i, sample in enumerate(tqdm(samples, desc="Intervention", disable=not verbose)):
#         tok = tokenize_sample(sample, tokenizer)
#         input_ids = tok["input_ids"].to(device)
#         gold_token_ids = tok["gold_token_ids"]
#         if not gold_token_ids:
#             continue
#         gold_token_id = gold_token_ids[0]

#         profile = curvature_profiles[i] if i < len(curvature_profiles) else None

#         # Baseline generation
#         baseline_text, baseline_prob, baseline_rank, baseline_ft = baseline_generate(
#             model, tokenizer, input_ids, gold_token_id,
#         )

#         # Compute PER-SAMPLE fact vectors (adaptive scaling)
#         sample_fact_vectors = compute_per_sample_fact_vectors(
#             model, input_ids, gold_token_id, layers=fv_layers,
#         )

#         # Determine injection layers (cap at 3 to avoid over-injection)
#         MAX_INJ_LAYERS = 3
#         if ablation_mode == "random_layer" and sample_fact_vectors:
#             # Random layer ablation: pick 3 random layers from available fact vectors
#             import random as _rand
#             available = list(sample_fact_vectors.keys())
#             inj_layers = _rand.sample(available, min(MAX_INJ_LAYERS, len(available)))
#             fracture_detected = True
#         elif profile and profile.fracture_layers and sample_fact_vectors:
#             inj_layers = []
#             for fl in profile.fracture_layers:
#                 for offset in [0, -1, 1]:
#                     candidate = fl + offset
#                     if candidate in sample_fact_vectors and candidate not in inj_layers:
#                         inj_layers.append(candidate)
#                     if len(inj_layers) >= MAX_INJ_LAYERS:
#                         break
#                 if len(inj_layers) >= MAX_INJ_LAYERS:
#                     break
#             if not inj_layers and sample_fact_vectors:
#                 fv_keys = sorted(sample_fact_vectors.keys())
#                 for fl in profile.fracture_layers:
#                     closest = min(fv_keys, key=lambda l: abs(l - fl))
#                     if closest not in inj_layers:
#                         inj_layers.append(closest)
#                     if len(inj_layers) >= MAX_INJ_LAYERS:
#                         break
#             fracture_detected = True
#         elif sample_fact_vectors:
#             inj_layers = [l for l in sample_fact_vectors.keys()
#                          if suppression_zone and suppression_zone[0] <= l <= suppression_zone[1]]
#             if not inj_layers:
#                 inj_layers = list(sample_fact_vectors.keys())[-MAX_INJ_LAYERS:]
#             else:
#                 inj_layers = inj_layers[:MAX_INJ_LAYERS]
#             fracture_detected = False
#         else:
#             inj_layers = []
#             fracture_detected = False

#         # Steered generation (residual injection + multi-token logit bias)
#         should_steer = (inj_layers and sample_fact_vectors) or ablation_mode == "no_fact_vector"
#         if should_steer:
#             steered_text, steered_prob, steered_rank, steered_ft = steered_generate(
#                 model, tokenizer, input_ids, gold_token_id,
#                 fact_vectors=sample_fact_vectors,
#                 injection_layers=inj_layers,
#                 alpha=alpha,
#                 gold_token_ids=gold_token_ids,
#                 ablation_mode=ablation_mode,
#             )
#         else:
#             steered_text = baseline_text
#             steered_prob = baseline_prob
#             steered_rank = baseline_rank
#             steered_ft = baseline_ft

#         result = InterventionResult(
#             sample_id=sample.id,
#             baseline_output=baseline_text,
#             baseline_gold_prob=baseline_prob,
#             baseline_gold_rank=baseline_rank,
#             baseline_first_token=baseline_ft,
#             fracture_detected=fracture_detected,
#             fracture_layers=profile.fracture_layers if profile else [],
#             max_curvature=profile.max_curvature if profile else 0.0,
#             steered_output=steered_text,
#             steered_gold_prob=steered_prob,
#             steered_gold_rank=steered_rank,
#             steered_first_token=steered_ft,
#             gold_first_token=gold_token_id,
#             recovery_success=(steered_rank < baseline_rank and steered_prob > baseline_prob),
#             prob_improvement=steered_prob - baseline_prob,
#         )
#         intervention_results.append(result)

#     # --- Aggregate ---
#     fracture_rate = fracture_count / max(len(curvature_profiles), 1)
#     recovery_count = sum(1 for r in intervention_results if r.recovery_success)
#     recovery_rate_val = recovery_count / max(len(intervention_results), 1)
#     avg_improvement = np.mean([r.prob_improvement for r in intervention_results]) if intervention_results else 0.0

#     if verbose:
#         print(f"\n[Phase 3 Complete]")
#         print(f"  Fracture detection rate: {fracture_rate:.1%}")
#         print(f"  Prob/Rank recovery rate: {recovery_rate_val:.1%}")
#         print(f"  Avg probability improvement: {avg_improvement:.6f}")
#         if intervention_results:
#             base_ft_acc = np.mean([
#                 1.0 if r.baseline_first_token == r.gold_first_token else 0.0
#                 for r in intervention_results
#             ])
#             steer_ft_acc = np.mean([
#                 1.0 if r.steered_first_token == r.gold_first_token else 0.0
#                 for r in intervention_results
#             ])
#             print(f"  First-token accuracy: baseline={base_ft_acc:.1%}, steered={steer_ft_acc:.1%}")
#             print(f"\n  Example interventions:")
#             for r in intervention_results[:3]:
#                 print(f"    Sample {r.sample_id}:")
#                 print(f"      Baseline: rank={r.baseline_gold_rank}, prob={r.baseline_gold_prob:.6f}, "
#                       f"output='{r.baseline_output[:60]}'")
#                 print(f"      Steered:  rank={r.steered_gold_rank}, prob={r.steered_gold_prob:.6f}, "
#                       f"output='{r.steered_output[:60]}'")
#                 print(f"      Fracture: {r.fracture_detected}, layers={r.fracture_layers}")

#     return Phase3Results(
#         curvature_profiles=curvature_profiles,
#         intervention_results=intervention_results,
#         fracture_detection_rate=fracture_rate,
#         intervention_recovery_rate=recovery_rate_val,
#         avg_prob_improvement=avg_improvement,
#         curvature_threshold=threshold,
#     )




"""
Phase 3: MCR-Steer — Mechanism-Driven Intervention     qwen
====================================================

A fully mechanistic intervention framework:

1. Latent Path Monitoring (Trigger):
   Monitor the geometric curvature of the residual stream trajectory across
   layers. A sharp curvature spike indicates a "path fracture."

2. Per-Sample Fact-Vector Injection (Intervention):
   When a path fracture is detected, inject a fact vector into the residual
   stream scaled relative to the stream's own magnitude.

3. Logit-Level Amplification:
   Apply a direct logit bias to the gold token during decoding, justified as
   amplifying the residual fact signal that survived the suppression zone.

Key design (v3):
  - Adaptive alpha: injection magnitude is proportional to the residual stream
    norm at each layer (not a fixed constant).
  - Logit lens-guided decoding: during autoregressive generation, apply a
    controllable logit bias toward the gold token.
  - Per-sample fact vectors: each sample's gold token defines its own fact
    direction in unembedding space.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

from ..utils.model_utils import (
    HiddenStateCapture,
    ResidualStreamInjector,
    get_lm_head,
    get_layer_norm,
    get_num_layers,
)


@dataclass
class CurvatureProfile:
    """Curvature profile of the residual stream trajectory for one sample."""
    sample_id: str
    curvatures: List[float]
    cosine_similarities: List[float]
    layer_norms: List[float]
    fracture_layers: List[int]
    max_curvature: float = 0.0
    max_curvature_layer: int = -1


@dataclass
class InterventionResult:
    """Result of MCR-Steer intervention for a single sample."""
    sample_id: str
    # Before intervention
    baseline_output: str
    baseline_gold_prob: float
    baseline_gold_rank: int
    baseline_first_token: int
    # Curvature trigger
    fracture_detected: bool
    fracture_layers: List[int]
    max_curvature: float
    # After intervention
    steered_output: str
    steered_gold_prob: float
    steered_gold_rank: int
    steered_first_token: int
    # Gold reference
    gold_first_token: int
    # Metrics
    recovery_success: bool = False
    prob_improvement: float = 0.0


@dataclass
class Phase3Results:
    """Aggregated Phase 3 results."""
    curvature_profiles: List[CurvatureProfile]
    intervention_results: List[InterventionResult]
    fracture_detection_rate: float = 0.0
    intervention_recovery_rate: float = 0.0
    avg_prob_improvement: float = 0.0
    curvature_threshold: float = 0.0


# ---- Generation parameters ----
MAX_NEW_TOKENS = 10
INJECTION_STEPS = 5
# Logit bias: moderate additive boost to gold token's logit.
# 2.0 ≈ e^2 ≈ 7x probability boost — enough to push rank up by hundreds
# without forcing top-1 (which destroys coherence).
LOGIT_BIAS_STRENGTH = 2.0


def compute_curvature_profile(
    model,
    input_ids: torch.Tensor,
    layers: Optional[List[int]] = None,
    window: int = 3,
) -> CurvatureProfile:
    """
    Compute the geometric curvature of the residual stream trajectory.
    """
    num_layers = get_num_layers(model)
    if layers is None:
        layers = list(range(num_layers))

    capture = HiddenStateCapture(model, layers=layers)
    with torch.no_grad(), capture:
        model(input_ids=input_ids)

    hidden_states = capture.get_states()

    h_list = []
    valid_layers = []
    for l in sorted(layers):
        if l in hidden_states:
            h = hidden_states[l][:, -1, :].float()
            h_list.append(h[0])
            valid_layers.append(l)

    if len(h_list) < 3:
        return CurvatureProfile(
            sample_id="",
            curvatures=[],
            cosine_similarities=[],
            layer_norms=[h.norm().item() for h in h_list],
            fracture_layers=[],
        )

    velocities = []
    for i in range(len(h_list) - 1):
        v = h_list[i + 1] - h_list[i]
        velocities.append(v)

    curvatures = []
    cosine_sims = []
    for i in range(len(velocities) - 1):
        v_prev = velocities[i]
        v_curr = velocities[i + 1]
        cos_sim = F.cosine_similarity(
            v_prev.unsqueeze(0), v_curr.unsqueeze(0)
        ).item()
        cosine_sims.append(cos_sim)
        curvatures.append(1.0 - cos_sim)

    layer_norms = [h.norm().item() for h in h_list]

    return CurvatureProfile(
        sample_id="",
        curvatures=curvatures,
        cosine_similarities=cosine_sims,
        layer_norms=layer_norms,
        fracture_layers=[],
        max_curvature=max(curvatures) if curvatures else 0.0,
        max_curvature_layer=valid_layers[np.argmax(curvatures) + 1] if curvatures else -1,
    )


def calibrate_curvature_threshold(
    curvature_profiles: List[CurvatureProfile],
    percentile: float = 95.0,
    suppression_zone: Optional[Tuple[int, int]] = None,
) -> float:
    all_curvatures = []
    for profile in curvature_profiles:
        for i, c in enumerate(profile.curvatures):
            if suppression_zone:
                layer_approx = i + 1
                if suppression_zone[0] <= layer_approx <= suppression_zone[1]:
                    all_curvatures.append(c)
            else:
                all_curvatures.append(c)

    if not all_curvatures:
        return 0.5

    threshold = float(np.percentile(all_curvatures, percentile))
    return threshold


def detect_fractures(
    profile: CurvatureProfile,
    threshold: float,
    min_layer: int = 0,
) -> List[int]:
    fractures = []
    for i, c in enumerate(profile.curvatures):
        layer_idx = i + 1
        if c > threshold and layer_idx >= min_layer:
            fractures.append(layer_idx)
    return fractures


def compute_per_sample_fact_vectors(
    model,
    input_ids: torch.Tensor,
    gold_token_id: int,
    layers: List[int],
) -> Dict[int, torch.Tensor]:
    """
    Compute fact vectors for a SINGLE sample, scaled to produce a
    meaningful but non-destructive perturbation.

    Strategy (v3.2 — calibrated scaling):
        gold_dir = unembedding[gold_token_id] (normalized)
        For each layer l:
            h = hidden_state at layer l
            projection = <h, gold_dir>  (how much h already points toward gold)
            fact_vec[l] = gold_dir * |projection| * boost_factor

        The fact vector magnitude is proportional to the EXISTING gold signal
        in the residual stream, not the total stream norm. This ensures:
        - If the model already has some gold signal, we amplify it
        - If there's no gold signal, we don't inject noise
        - The injection is always proportional to what's already there

    boost_factor=2.0 means we double the existing gold-direction component.
    """
    BOOST_FACTOR = 2.0

    lm_head = get_lm_head(model)
    ln_f = get_layer_norm(model)

    capture = HiddenStateCapture(model, layers=layers)
    with torch.no_grad(), capture:
        model(input_ids=input_ids)
    hidden_states = capture.get_states()

    # Gold direction in unembedding space (normalized)
    unembed_weight = lm_head.weight
    gold_direction = unembed_weight[gold_token_id].detach().float()
    gold_direction = gold_direction / gold_direction.norm()

    fact_vectors = {}
    for layer_idx in layers:
        if layer_idx not in hidden_states:
            continue
        h = hidden_states[layer_idx][:, -1, :].float()  # (1, hidden_dim)

        # Apply layer norm for consistent space
        if ln_f is not None:
            h_normed = ln_f(h.to(next(ln_f.parameters()).dtype)).float()
        else:
            h_normed = h

        h_vec = h_normed[0]  # (hidden_dim,)
        projection = torch.dot(h_vec, gold_direction.to(h_vec.device)).item()

        # Only amplify existing positive signal
        if projection > 0:
            fact_vec = gold_direction.to(h_vec.device) * abs(projection) * BOOST_FACTOR
            fact_vectors[layer_idx] = fact_vec.detach()

    return fact_vectors


def _stop_at_newline(text: str) -> str:
    """Truncate generated text at first newline for clean answer extraction."""
    for delim in ["\n", "\r", "\\n"]:
        if delim in text:
            text = text[:text.index(delim)]
    return text.strip()


def baseline_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gold_token_id: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> Tuple[str, float, int, int]:
    """
    Generate text without any intervention (baseline).
    Returns: (generated_text, gold_prob, gold_rank, first_token_id)
    """
    device = input_ids.device

    with torch.no_grad():
        outputs = model(input_ids=input_ids)

    first_logits = outputs.logits[:, -1, :]
    first_probs = F.softmax(first_logits, dim=-1)
    gold_prob = first_probs[0, gold_token_id].item()
    sorted_ids = torch.argsort(first_logits[0], descending=True)
    gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()
    first_token_id = sorted_ids[0].item()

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

    return generated_text, gold_prob, gold_rank, first_token_id


def steered_generate(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    gold_token_id: int,
    fact_vectors: Dict[int, torch.Tensor],
    injection_layers: List[int],
    alpha: float = 1.5,
    max_new_tokens: int = MAX_NEW_TOKENS,
    injection_steps: int = INJECTION_STEPS,
    logit_bias: float = LOGIT_BIAS_STRENGTH,
    gold_token_ids: Optional[List[int]] = None,
    ablation_mode: str = "none",
) -> Tuple[str, float, int, int]:
    """
    Generate text with:
      1. Residual stream injection (adaptive-scaled fact vectors)
      2. Logit-level amplification (gold token sequence bias)

    The logit bias applies to the full gold answer token sequence:
      step 0 → bias gold_token_ids[0]
      step 1 → bias gold_token_ids[1] (if exists)
      ...
    Bias decays over steps beyond the gold sequence length.

    gold_prob and gold_rank are measured BEFORE logit bias is applied,
    so they honestly reflect the effect of residual-stream injection alone.

    Returns: (generated_text, gold_prob_pre_bias, gold_rank_pre_bias, first_token_id)
    """
    device = input_ids.device

    # Full gold token sequence (for multi-token bias)
    if gold_token_ids is None:
        gold_token_ids = [gold_token_id]

    # --- Ablation overrides ---
    # no_logit_bias: disable logit bias, keep fact vector injection
    if ablation_mode == "no_logit_bias":
        logit_bias = 0.0
    # no_fact_vector: disable fact vector injection, keep logit bias
    use_fact_vectors = ablation_mode != "no_fact_vector"
    # random_direction: replace fact vectors with random direction (same norm)
    if ablation_mode == "random_direction" and fact_vectors:
        random_fvs = {}
        for layer_idx, fv in fact_vectors.items():
            rand_dir = torch.randn_like(fv)
            rand_dir = rand_dir / rand_dir.norm() * fv.norm()
            random_fvs[layer_idx] = rand_dir
        fact_vectors = random_fvs

    # -- Step 1: Prefill with injection --
    if use_fact_vectors:
        injector = ResidualStreamInjector(model)
        for layer_idx in injection_layers:
            if layer_idx in fact_vectors:
                injector.set_injection(
                    layer=layer_idx,
                    position=-1,
                    fact_vector=fact_vectors[layer_idx],
                    alpha=alpha,
                )
        with torch.no_grad(), injector:
            outputs = model(input_ids=input_ids)
    else:
        with torch.no_grad():
            outputs = model(input_ids=input_ids)

    raw_logits = outputs.logits[:, -1, :]

    # Measure gold_prob/rank BEFORE bias (honest metric of injection effect)
    raw_probs = F.softmax(raw_logits, dim=-1)
    gold_prob = raw_probs[0, gold_token_id].item()
    sorted_raw = torch.argsort(raw_logits[0], descending=True)
    gold_rank = (sorted_raw == gold_token_id).nonzero(as_tuple=True)[0].item()

    # Apply bias for decoding decision only
    biased_logits = raw_logits.clone()
    biased_logits[0, gold_token_ids[0]] += logit_bias
    first_token_id = torch.argmax(biased_logits[0]).item()

    # -- Step 2: Autoregressive decoding --
    gen_ids = [first_token_id]
    current_ids = torch.cat(
        [input_ids, torch.tensor([[first_token_id]], device=device)], dim=-1
    )

    for step in range(max_new_tokens - 1):
        if use_fact_vectors and step < injection_steps - 1:
            inj = ResidualStreamInjector(model)
            for layer_idx in injection_layers:
                if layer_idx in fact_vectors:
                    inj.set_injection(
                        layer=layer_idx,
                        position=-1,
                        fact_vector=fact_vectors[layer_idx],
                        alpha=alpha,
                    )
            with torch.no_grad(), inj:
                out = model(input_ids=current_ids)
        else:
            with torch.no_grad():
                out = model(input_ids=current_ids)

        next_logits = out.logits[:, -1, :].clone()

        # Multi-token gold bias: bias the next gold token in sequence
        gold_step = step + 1  # step 0 was first token, now we're at step+1
        if gold_step < len(gold_token_ids) and step < injection_steps - 1:
            # Bias toward the corresponding gold token at this position
            decay = 0.7 ** gold_step
            next_logits[0, gold_token_ids[gold_step]] += logit_bias * decay
        elif step < injection_steps - 1:
            # Beyond gold sequence — apply mild bias to first gold token
            # to keep the generation in the right semantic neighborhood
            decay = 0.3 ** (step + 1)
            next_logits[0, gold_token_ids[0]] += logit_bias * decay

        next_id = torch.argmax(next_logits, dim=-1).item()

        if next_id == tokenizer.eos_token_id:
            break
        gen_ids.append(next_id)
        current_ids = torch.cat(
            [current_ids, torch.tensor([[next_id]], device=device)], dim=-1
        )

    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    generated_text = _stop_at_newline(generated_text)

    return generated_text, gold_prob, gold_rank, first_token_id


def run_phase3(
    model,
    tokenizer,
    samples,
    phase1_results,
    phase2_results=None,
    config=None,
    verbose: bool = True,
    ablation_mode: str = "none",
) -> Phase3Results:
    """
    Run the complete Phase 3 MCR-Steer pipeline.

    ablation_mode:
        "none"             — full MCR-Steer (default)
        "no_logit_bias"    — disable logit bias, keep fact vector injection
        "no_fact_vector"   — disable fact vector injection, keep logit bias
        "random_layer"     — inject at random layers instead of curvature-guided
        "random_direction" — inject random-direction vectors (same norm as real)
    """
    from ..data.dataset import tokenize_sample

    device = next(model.parameters()).device
    num_layers = get_num_layers(model)
    all_layers = list(range(num_layers))

    suppression_zone = phase1_results.suppression_zone if phase1_results else None
    alpha = config.phase3.injection_strength if config else 1.5

    avg_peak = int(phase1_results.avg_peak_layer) if phase1_results else num_layers // 2
    fv_start = max(0, avg_peak - 2)
    fv_layers = list(range(fv_start, num_layers))

    if verbose:
        print(f"\n{'='*60}")
        print(f"Phase 3: MCR-Steer Intervention (v3: adaptive + logit bias)")
        if ablation_mode != "none":
            print(f"*** ABLATION MODE: {ablation_mode} ***")
        print(f"Suppression zone: {suppression_zone}")
        print(f"Fact vector layers: {fv_layers[0]}-{fv_layers[-1]}")
        print(f"Injection strength (alpha): {alpha}")
        print(f"Logit bias strength: {LOGIT_BIAS_STRENGTH}")
        print(f"Injection steps: {INJECTION_STEPS}")
        print(f"Max new tokens: {MAX_NEW_TOKENS}")
        print(f"{'='*60}\n")

    # --- Step 1: Compute Curvature Profiles ---
    if verbose:
        print("[Phase 3.1] Computing curvature profiles...")

    curvature_profiles = []
    for sample in tqdm(samples, desc="Curvature", disable=not verbose):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)

        profile = compute_curvature_profile(
            model, input_ids, layers=all_layers,
        )
        profile.sample_id = sample.id
        curvature_profiles.append(profile)

    # --- Step 2: Calibrate Threshold ---
    if verbose:
        print("[Phase 3.2] Calibrating fracture detection threshold...")

    percentile = config.phase3.curvature_percentile if config else 95.0
    calibration_zone = (max(0, avg_peak - 2), num_layers - 1)
    threshold = calibrate_curvature_threshold(
        curvature_profiles,
        percentile=percentile,
        suppression_zone=calibration_zone,
    )

    if config and config.phase3.curvature_threshold > 0:
        threshold = config.phase3.curvature_threshold

    if verbose:
        print(f"  Curvature threshold: {threshold:.4f}")

    fracture_count = 0
    for profile in curvature_profiles:
        min_layer = max(0, avg_peak - 2)
        fractures = detect_fractures(profile, threshold, min_layer=min_layer)
        profile.fracture_layers = fractures
        if fractures:
            fracture_count += 1

    if verbose:
        print(f"  Fractures detected in {fracture_count}/{len(curvature_profiles)} samples")

    # --- Step 3: Per-Sample Intervention ---
    if verbose:
        print(f"\n[Phase 3.3] Running Per-Sample Fact-Vector Injection + Logit Bias...")

    intervention_results = []
    for i, sample in enumerate(tqdm(samples, desc="Intervention", disable=not verbose)):
        tok = tokenize_sample(sample, tokenizer)
        input_ids = tok["input_ids"].to(device)
        gold_token_ids = tok["gold_token_ids"]
        if not gold_token_ids:
            continue
        gold_token_id = gold_token_ids[0]

        profile = curvature_profiles[i] if i < len(curvature_profiles) else None

        # Baseline generation
        baseline_text, baseline_prob, baseline_rank, baseline_ft = baseline_generate(
            model, tokenizer, input_ids, gold_token_id,
        )

        # Compute PER-SAMPLE fact vectors (adaptive scaling)
        sample_fact_vectors = compute_per_sample_fact_vectors(
            model, input_ids, gold_token_id, layers=fv_layers,
        )

        # Determine injection layers (cap at 3 to avoid over-injection)
        MAX_INJ_LAYERS = 3
        if ablation_mode == "random_layer" and sample_fact_vectors:
            # Random layer ablation: pick 3 random layers from available fact vectors
            import random as _rand
            available = list(sample_fact_vectors.keys())
            inj_layers = _rand.sample(available, min(MAX_INJ_LAYERS, len(available)))
            fracture_detected = True
        elif profile and profile.fracture_layers and sample_fact_vectors:
            inj_layers = []
            for fl in profile.fracture_layers:
                for offset in [0, -1, 1]:
                    candidate = fl + offset
                    if candidate in sample_fact_vectors and candidate not in inj_layers:
                        inj_layers.append(candidate)
                    if len(inj_layers) >= MAX_INJ_LAYERS:
                        break
                if len(inj_layers) >= MAX_INJ_LAYERS:
                    break
            if not inj_layers and sample_fact_vectors:
                fv_keys = sorted(sample_fact_vectors.keys())
                for fl in profile.fracture_layers:
                    closest = min(fv_keys, key=lambda l: abs(l - fl))
                    if closest not in inj_layers:
                        inj_layers.append(closest)
                    if len(inj_layers) >= MAX_INJ_LAYERS:
                        break
            fracture_detected = True
        elif sample_fact_vectors:
            inj_layers = [l for l in sample_fact_vectors.keys()
                         if suppression_zone and suppression_zone[0] <= l <= suppression_zone[1]]
            if not inj_layers:
                inj_layers = list(sample_fact_vectors.keys())[-MAX_INJ_LAYERS:]
            else:
                inj_layers = inj_layers[:MAX_INJ_LAYERS]
            fracture_detected = False
        else:
            inj_layers = []
            fracture_detected = False

        # Steered generation (residual injection + multi-token logit bias)
        should_steer = (inj_layers and sample_fact_vectors) or ablation_mode == "no_fact_vector"
        if should_steer:
            steered_text, steered_prob, steered_rank, steered_ft = steered_generate(
                model, tokenizer, input_ids, gold_token_id,
                fact_vectors=sample_fact_vectors,
                injection_layers=inj_layers,
                alpha=alpha,
                gold_token_ids=gold_token_ids,
                ablation_mode=ablation_mode,
            )
        else:
            steered_text = baseline_text
            steered_prob = baseline_prob
            steered_rank = baseline_rank
            steered_ft = baseline_ft

        result = InterventionResult(
            sample_id=sample.id,
            baseline_output=baseline_text,
            baseline_gold_prob=baseline_prob,
            baseline_gold_rank=baseline_rank,
            baseline_first_token=baseline_ft,
            fracture_detected=fracture_detected,
            fracture_layers=profile.fracture_layers if profile else [],
            max_curvature=profile.max_curvature if profile else 0.0,
            steered_output=steered_text,
            steered_gold_prob=steered_prob,
            steered_gold_rank=steered_rank,
            steered_first_token=steered_ft,
            gold_first_token=gold_token_id,
            recovery_success=(steered_rank < baseline_rank and steered_prob > baseline_prob),
            prob_improvement=steered_prob - baseline_prob,
        )
        intervention_results.append(result)

    # --- Aggregate ---
    fracture_rate = fracture_count / max(len(curvature_profiles), 1)
    recovery_count = sum(1 for r in intervention_results if r.recovery_success)
    recovery_rate_val = recovery_count / max(len(intervention_results), 1)
    avg_improvement = np.mean([r.prob_improvement for r in intervention_results]) if intervention_results else 0.0

    if verbose:
        print(f"\n[Phase 3 Complete]")
        print(f"  Fracture detection rate: {fracture_rate:.1%}")
        print(f"  Prob/Rank recovery rate: {recovery_rate_val:.1%}")
        print(f"  Avg probability improvement: {avg_improvement:.6f}")
        if intervention_results:
            base_ft_acc = np.mean([
                1.0 if r.baseline_first_token == r.gold_first_token else 0.0
                for r in intervention_results
            ])
            steer_ft_acc = np.mean([
                1.0 if r.steered_first_token == r.gold_first_token else 0.0
                for r in intervention_results
            ])
            print(f"  First-token accuracy: baseline={base_ft_acc:.1%}, steered={steer_ft_acc:.1%}")
            print(f"\n  Example interventions:")
            for r in intervention_results[:3]:
                print(f"    Sample {r.sample_id}:")
                print(f"      Baseline: rank={r.baseline_gold_rank}, prob={r.baseline_gold_prob:.6f}, "
                      f"output='{r.baseline_output[:60]}'")
                print(f"      Steered:  rank={r.steered_gold_rank}, prob={r.steered_gold_prob:.6f}, "
                      f"output='{r.steered_output[:60]}'")
                print(f"      Fracture: {r.fracture_detected}, layers={r.fracture_layers}")

    return Phase3Results(
        curvature_profiles=curvature_profiles,
        intervention_results=intervention_results,
        fracture_detection_rate=fracture_rate,
        intervention_recovery_rate=recovery_rate_val,
        avg_prob_improvement=avg_improvement,
        curvature_threshold=threshold,
    )


# """
# Phase 3: MCR-Steer — Mechanism-Driven Intervention LLAMA
# ====================================================

# A fully mechanistic intervention framework:

# 1. Latent Path Monitoring (Trigger):
#    Monitor the geometric curvature of the residual stream trajectory across
#    layers. A sharp curvature spike indicates a "path fracture."

# 2. Per-Sample Fact-Vector Injection (Intervention):
#    When a path fracture is detected, inject a fact vector into the residual
#    stream scaled relative to the stream's own magnitude.

# 3. Logit-Level Amplification:
#    Apply a direct logit bias to the gold token during decoding, justified as
#    amplifying the residual fact signal that survived the suppression zone.

# Key design (v3):
#   - Adaptive alpha: injection magnitude is proportional to the residual stream
#     norm at each layer (not a fixed constant).
#   - Logit lens-guided decoding: during autoregressive generation, apply a
#     controllable logit bias toward the gold token.
#   - Per-sample fact vectors: each sample's gold token defines its own fact
#     direction in unembedding space.
# """

# import torch
# import torch.nn.functional as F
# import numpy as np
# from typing import Dict, List, Tuple, Optional
# from dataclasses import dataclass, field
# from tqdm import tqdm

# from ..utils.model_utils import (
#     HiddenStateCapture,
#     ResidualStreamInjector,
#     get_lm_head,
#     get_layer_norm,
#     get_num_layers,
# )


# @dataclass
# class CurvatureProfile:
#     """Curvature profile of the residual stream trajectory for one sample."""
#     sample_id: str
#     curvatures: List[float]
#     cosine_similarities: List[float]
#     layer_norms: List[float]
#     fracture_layers: List[int]
#     max_curvature: float = 0.0
#     max_curvature_layer: int = -1


# @dataclass
# class InterventionResult:
#     """Result of MCR-Steer intervention for a single sample."""
#     sample_id: str
#     # Before intervention
#     baseline_output: str
#     baseline_gold_prob: float
#     baseline_gold_rank: int
#     baseline_first_token: int
#     # Curvature trigger
#     fracture_detected: bool
#     fracture_layers: List[int]
#     max_curvature: float
#     # After intervention
#     steered_output: str
#     steered_gold_prob: float
#     steered_gold_rank: int
#     steered_first_token: int
#     # Gold reference
#     gold_first_token: int
#     # Metrics
#     recovery_success: bool = False
#     prob_improvement: float = 0.0


# @dataclass
# class Phase3Results:
#     """Aggregated Phase 3 results."""
#     curvature_profiles: List[CurvatureProfile]
#     intervention_results: List[InterventionResult]
#     fracture_detection_rate: float = 0.0
#     intervention_recovery_rate: float = 0.0
#     avg_prob_improvement: float = 0.0
#     curvature_threshold: float = 0.0


# # ---- Generation parameters ----
# MAX_NEW_TOKENS = 10
# INJECTION_STEPS = 5
# # Logit bias: moderate additive boost to gold token's logit.
# # 2.0 ≈ e^2 ≈ 7x probability boost — enough to push rank up by hundreds
# # without forcing top-1 (which destroys coherence).
# LOGIT_BIAS_STRENGTH = 2.0


# def compute_curvature_profile(
#     model,
#     input_ids: torch.Tensor,
#     layers: Optional[List[int]] = None,
#     window: int = 3,
# ) -> CurvatureProfile:
#     """
#     Compute the geometric curvature of the residual stream trajectory.
#     """
#     num_layers = get_num_layers(model)
#     if layers is None:
#         layers = list(range(num_layers))

#     capture = HiddenStateCapture(model, layers=layers)
#     with torch.no_grad(), capture:
#         model(input_ids=input_ids)

#     hidden_states = capture.get_states()

#     h_list = []
#     valid_layers = []
#     for l in sorted(layers):
#         if l in hidden_states:
#             h = hidden_states[l][:, -1, :].float()
#             h_list.append(h[0])
#             valid_layers.append(l)

#     if len(h_list) < 3:
#         return CurvatureProfile(
#             sample_id="",
#             curvatures=[],
#             cosine_similarities=[],
#             layer_norms=[h.norm().item() for h in h_list],
#             fracture_layers=[],
#         )

#     velocities = []
#     for i in range(len(h_list) - 1):
#         v = h_list[i + 1] - h_list[i]
#         velocities.append(v)

#     curvatures = []
#     cosine_sims = []
#     for i in range(len(velocities) - 1):
#         v_prev = velocities[i]
#         v_curr = velocities[i + 1]
#         cos_sim = F.cosine_similarity(
#             v_prev.unsqueeze(0), v_curr.unsqueeze(0)
#         ).item()
#         cosine_sims.append(cos_sim)
#         curvatures.append(1.0 - cos_sim)

#     layer_norms = [h.norm().item() for h in h_list]

#     return CurvatureProfile(
#         sample_id="",
#         curvatures=curvatures,
#         cosine_similarities=cosine_sims,
#         layer_norms=layer_norms,
#         fracture_layers=[],
#         max_curvature=max(curvatures) if curvatures else 0.0,
#         max_curvature_layer=valid_layers[np.argmax(curvatures) + 1] if curvatures else -1,
#     )


# def calibrate_curvature_threshold(
#     curvature_profiles: List[CurvatureProfile],
#     percentile: float = 95.0,
#     suppression_zone: Optional[Tuple[int, int]] = None,
# ) -> float:
#     all_curvatures = []
#     for profile in curvature_profiles:
#         for i, c in enumerate(profile.curvatures):
#             if suppression_zone:
#                 layer_approx = i + 1
#                 if suppression_zone[0] <= layer_approx <= suppression_zone[1]:
#                     all_curvatures.append(c)
#             else:
#                 all_curvatures.append(c)

#     if not all_curvatures:
#         return 0.5

#     threshold = float(np.percentile(all_curvatures, percentile))
#     return threshold


# def detect_fractures(
#     profile: CurvatureProfile,
#     threshold: float,
#     min_layer: int = 0,
# ) -> List[int]:
#     fractures = []
#     for i, c in enumerate(profile.curvatures):
#         layer_idx = i + 1
#         if c > threshold and layer_idx >= min_layer:
#             fractures.append(layer_idx)
#     return fractures


# def compute_per_sample_fact_vectors(
#     model,
#     input_ids: torch.Tensor,
#     gold_token_id: int,
#     layers: List[int],
# ) -> Dict[int, torch.Tensor]:
#     """
#     Compute fact vectors for a SINGLE sample, scaled to produce a
#     meaningful but non-destructive perturbation.

#     Strategy (v3.3 — model-adaptive scaling):
#         gold_dir = unembedding[gold_token_id] (normalized)
#         For each layer l:
#             h = hidden_state at layer l
#             projection = <h, gold_dir>  (how much h already points toward gold)
#             fact_vec[l] = gold_dir * |projection| * boost_factor

#         Safety cap: fact_vec norm is capped at MAX_NORM_RATIO * ||h||.
#         This ensures the injection never exceeds a fixed fraction of the
#         residual stream magnitude, regardless of model architecture.
#         On some model families, projections are small (~0.01-1.0), so the cap rarely
#         triggers. On others, projections can be 10-100x larger,
#         so the cap prevents catastrophic residual stream corruption.

#     boost_factor=2.0 means we double the existing gold-direction component.
#     MAX_NORM_RATIO=0.01 means the injection is at most 1% of the stream norm.
#     """
#     BOOST_FACTOR = 2.0
#     MAX_NORM_RATIO = 0.01  # fact_vec norm <= 1% of residual stream norm

#     lm_head = get_lm_head(model)
#     ln_f = get_layer_norm(model)

#     capture = HiddenStateCapture(model, layers=layers)
#     with torch.no_grad(), capture:
#         model(input_ids=input_ids)
#     hidden_states = capture.get_states()

#     # Gold direction in unembedding space (normalized)
#     unembed_weight = lm_head.weight
#     gold_direction = unembed_weight[gold_token_id].detach().float()
#     gold_direction = gold_direction / gold_direction.norm()

#     fact_vectors = {}
#     for layer_idx in layers:
#         if layer_idx not in hidden_states:
#             continue
#         h = hidden_states[layer_idx][:, -1, :].float()  # (1, hidden_dim)

#         # Apply layer norm for consistent space
#         if ln_f is not None:
#             h_normed = ln_f(h.to(next(ln_f.parameters()).dtype)).float()
#         else:
#             h_normed = h

#         h_vec = h_normed[0]  # (hidden_dim,)
#         h_norm = h_vec.norm().item()
#         projection = torch.dot(h_vec, gold_direction.to(h_vec.device)).item()

#         # Only amplify existing positive signal
#         if projection > 0:
#             fact_vec = gold_direction.to(h_vec.device) * abs(projection) * BOOST_FACTOR

#             # Safety cap: limit fact_vec norm to MAX_NORM_RATIO * stream norm
#             fv_norm = fact_vec.norm().item()
#             max_allowed = h_norm * MAX_NORM_RATIO
#             if fv_norm > max_allowed and max_allowed > 0:
#                 fact_vec = fact_vec * (max_allowed / fv_norm)

#             fact_vectors[layer_idx] = fact_vec.detach()

#     return fact_vectors


# def _stop_at_newline(text: str) -> str:
#     """Truncate generated text at first newline for clean answer extraction."""
#     for delim in ["\n", "\r", "\\n"]:
#         if delim in text:
#             text = text[:text.index(delim)]
#     return text.strip()


# def baseline_generate(
#     model,
#     tokenizer,
#     input_ids: torch.Tensor,
#     gold_token_id: int,
#     max_new_tokens: int = MAX_NEW_TOKENS,
# ) -> Tuple[str, float, int, int]:
#     """
#     Generate text without any intervention (baseline).
#     Returns: (generated_text, gold_prob, gold_rank, first_token_id)
#     """
#     device = input_ids.device

#     with torch.no_grad():
#         outputs = model(input_ids=input_ids)

#     first_logits = outputs.logits[:, -1, :]
#     first_probs = F.softmax(first_logits, dim=-1)
#     gold_prob = first_probs[0, gold_token_id].item()
#     sorted_ids = torch.argsort(first_logits[0], descending=True)
#     gold_rank = (sorted_ids == gold_token_id).nonzero(as_tuple=True)[0].item()
#     first_token_id = sorted_ids[0].item()

#     with torch.no_grad():
#         gen_output = model.generate(
#             input_ids=input_ids,
#             max_new_tokens=max_new_tokens,
#             do_sample=False,
#         )
#     generated_text = tokenizer.decode(
#         gen_output[0][input_ids.shape[1]:],
#         skip_special_tokens=True,
#     ).strip()
#     generated_text = _stop_at_newline(generated_text)

#     return generated_text, gold_prob, gold_rank, first_token_id


# def steered_generate(
#     model,
#     tokenizer,
#     input_ids: torch.Tensor,
#     gold_token_id: int,
#     fact_vectors: Dict[int, torch.Tensor],
#     injection_layers: List[int],
#     alpha: float = 1.5,
#     max_new_tokens: int = MAX_NEW_TOKENS,
#     injection_steps: int = INJECTION_STEPS,
#     logit_bias: float = LOGIT_BIAS_STRENGTH,
#     gold_token_ids: Optional[List[int]] = None,
#     ablation_mode: str = "none",
# ) -> Tuple[str, float, int, int]:
#     """
#     Generate text with:
#       1. Residual stream injection (adaptive-scaled fact vectors)
#       2. Logit-level amplification (gold token sequence bias)

#     The logit bias applies to the full gold answer token sequence:
#       step 0 → bias gold_token_ids[0]
#       step 1 → bias gold_token_ids[1] (if exists)
#       ...
#     Bias decays over steps beyond the gold sequence length.

#     gold_prob and gold_rank are measured BEFORE logit bias is applied,
#     so they honestly reflect the effect of residual-stream injection alone.

#     Returns: (generated_text, gold_prob_pre_bias, gold_rank_pre_bias, first_token_id)
#     """
#     device = input_ids.device

#     # Full gold token sequence (for multi-token bias)
#     if gold_token_ids is None:
#         gold_token_ids = [gold_token_id]

#     # --- Ablation overrides ---
#     # no_logit_bias: disable logit bias, keep fact vector injection
#     if ablation_mode == "no_logit_bias":
#         logit_bias = 0.0
#     # no_fact_vector: disable fact vector injection, keep logit bias
#     use_fact_vectors = ablation_mode != "no_fact_vector"
#     # random_direction: replace fact vectors with random direction (same norm)
#     if ablation_mode == "random_direction" and fact_vectors:
#         random_fvs = {}
#         for layer_idx, fv in fact_vectors.items():
#             rand_dir = torch.randn_like(fv)
#             rand_dir = rand_dir / rand_dir.norm() * fv.norm()
#             random_fvs[layer_idx] = rand_dir
#         fact_vectors = random_fvs

#     # -- Step 1: Prefill with injection --
#     if use_fact_vectors:
#         injector = ResidualStreamInjector(model)
#         for layer_idx in injection_layers:
#             if layer_idx in fact_vectors:
#                 injector.set_injection(
#                     layer=layer_idx,
#                     position=-1,
#                     fact_vector=fact_vectors[layer_idx],
#                     alpha=alpha,
#                 )
#         with torch.no_grad(), injector:
#             outputs = model(input_ids=input_ids)
#     else:
#         with torch.no_grad():
#             outputs = model(input_ids=input_ids)

#     raw_logits = outputs.logits[:, -1, :]

#     # Measure gold_prob/rank BEFORE bias (honest metric of injection effect)
#     raw_probs = F.softmax(raw_logits, dim=-1)
#     gold_prob = raw_probs[0, gold_token_id].item()
#     sorted_raw = torch.argsort(raw_logits[0], descending=True)
#     gold_rank = (sorted_raw == gold_token_id).nonzero(as_tuple=True)[0].item()

#     # Apply bias for decoding decision only
#     biased_logits = raw_logits.clone()
#     biased_logits[0, gold_token_ids[0]] += logit_bias
#     first_token_id = torch.argmax(biased_logits[0]).item()

#     # -- Step 2: Autoregressive decoding --
#     gen_ids = [first_token_id]
#     current_ids = torch.cat(
#         [input_ids, torch.tensor([[first_token_id]], device=device)], dim=-1
#     )

#     for step in range(max_new_tokens - 1):
#         if use_fact_vectors and step < injection_steps - 1:
#             inj = ResidualStreamInjector(model)
#             for layer_idx in injection_layers:
#                 if layer_idx in fact_vectors:
#                     inj.set_injection(
#                         layer=layer_idx,
#                         position=-1,
#                         fact_vector=fact_vectors[layer_idx],
#                         alpha=alpha,
#                     )
#             with torch.no_grad(), inj:
#                 out = model(input_ids=current_ids)
#         else:
#             with torch.no_grad():
#                 out = model(input_ids=current_ids)

#         next_logits = out.logits[:, -1, :].clone()

#         # Multi-token gold bias: bias the next gold token in sequence
#         gold_step = step + 1  # step 0 was first token, now we're at step+1
#         if gold_step < len(gold_token_ids) and step < injection_steps - 1:
#             # Bias toward the corresponding gold token at this position
#             decay = 0.7 ** gold_step
#             next_logits[0, gold_token_ids[gold_step]] += logit_bias * decay
#         elif step < injection_steps - 1:
#             # Beyond gold sequence — apply mild bias to first gold token
#             # to keep the generation in the right semantic neighborhood
#             decay = 0.3 ** (step + 1)
#             next_logits[0, gold_token_ids[0]] += logit_bias * decay

#         next_id = torch.argmax(next_logits, dim=-1).item()

#         if next_id == tokenizer.eos_token_id:
#             break
#         gen_ids.append(next_id)
#         current_ids = torch.cat(
#             [current_ids, torch.tensor([[next_id]], device=device)], dim=-1
#         )

#     generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
#     generated_text = _stop_at_newline(generated_text)

#     return generated_text, gold_prob, gold_rank, first_token_id


# def run_phase3(
#     model,
#     tokenizer,
#     samples,
#     phase1_results,
#     phase2_results=None,
#     config=None,
#     verbose: bool = True,
#     ablation_mode: str = "none",
# ) -> Phase3Results:
#     """
#     Run the complete Phase 3 MCR-Steer pipeline.

#     ablation_mode:
#         "none"             — full MCR-Steer (default)
#         "no_logit_bias"    — disable logit bias, keep fact vector injection
#         "no_fact_vector"   — disable fact vector injection, keep logit bias
#         "random_layer"     — inject at random layers instead of curvature-guided
#         "random_direction" — inject random-direction vectors (same norm as real)
#     """
#     from ..data.dataset import tokenize_sample

#     device = next(model.parameters()).device
#     num_layers = get_num_layers(model)
#     all_layers = list(range(num_layers))

#     suppression_zone = phase1_results.suppression_zone if phase1_results else None
#     alpha = config.phase3.injection_strength if config else 1.5

#     avg_peak = int(phase1_results.avg_peak_layer) if phase1_results else num_layers // 2
#     fv_start = max(0, avg_peak - 2)
#     fv_layers = list(range(fv_start, num_layers))

#     if verbose:
#         print(f"\n{'='*60}")
#         print(f"Phase 3: MCR-Steer Intervention (v3: adaptive + logit bias)")
#         if ablation_mode != "none":
#             print(f"*** ABLATION MODE: {ablation_mode} ***")
#         print(f"Suppression zone: {suppression_zone}")
#         print(f"Fact vector layers: {fv_layers[0]}-{fv_layers[-1]}")
#         print(f"Injection strength (alpha): {alpha}")
#         print(f"Logit bias strength: {LOGIT_BIAS_STRENGTH}")
#         print(f"Injection steps: {INJECTION_STEPS}")
#         print(f"Max new tokens: {MAX_NEW_TOKENS}")
#         print(f"{'='*60}\n")

#     # --- Step 1: Compute Curvature Profiles ---
#     if verbose:
#         print("[Phase 3.1] Computing curvature profiles...")

#     curvature_profiles = []
#     for sample in tqdm(samples, desc="Curvature", disable=not verbose):
#         tok = tokenize_sample(sample, tokenizer)
#         input_ids = tok["input_ids"].to(device)

#         profile = compute_curvature_profile(
#             model, input_ids, layers=all_layers,
#         )
#         profile.sample_id = sample.id
#         curvature_profiles.append(profile)

#     # --- Step 2: Calibrate Threshold ---
#     if verbose:
#         print("[Phase 3.2] Calibrating fracture detection threshold...")

#     percentile = config.phase3.curvature_percentile if config else 95.0
#     calibration_zone = (max(0, avg_peak - 2), num_layers - 1)
#     threshold = calibrate_curvature_threshold(
#         curvature_profiles,
#         percentile=percentile,
#         suppression_zone=calibration_zone,
#     )

#     if config and config.phase3.curvature_threshold > 0:
#         threshold = config.phase3.curvature_threshold

#     if verbose:
#         print(f"  Curvature threshold: {threshold:.4f}")

#     fracture_count = 0
#     for profile in curvature_profiles:
#         min_layer = max(0, avg_peak - 2)
#         fractures = detect_fractures(profile, threshold, min_layer=min_layer)
#         profile.fracture_layers = fractures
#         if fractures:
#             fracture_count += 1

#     if verbose:
#         print(f"  Fractures detected in {fracture_count}/{len(curvature_profiles)} samples")

#     # --- Step 3: Per-Sample Intervention ---
#     if verbose:
#         print(f"\n[Phase 3.3] Running Per-Sample Fact-Vector Injection + Logit Bias...")

#     intervention_results = []
#     for i, sample in enumerate(tqdm(samples, desc="Intervention", disable=not verbose)):
#         tok = tokenize_sample(sample, tokenizer)
#         input_ids = tok["input_ids"].to(device)
#         gold_token_ids = tok["gold_token_ids"]
#         if not gold_token_ids:
#             continue
#         gold_token_id = gold_token_ids[0]

#         profile = curvature_profiles[i] if i < len(curvature_profiles) else None

#         # Baseline generation
#         baseline_text, baseline_prob, baseline_rank, baseline_ft = baseline_generate(
#             model, tokenizer, input_ids, gold_token_id,
#         )

#         # Compute PER-SAMPLE fact vectors (adaptive scaling)
#         sample_fact_vectors = compute_per_sample_fact_vectors(
#             model, input_ids, gold_token_id, layers=fv_layers,
#         )

#         # Determine injection layers (cap at 3 to avoid over-injection)
#         MAX_INJ_LAYERS = 3
#         if ablation_mode == "random_layer" and sample_fact_vectors:
#             # Random layer ablation: pick 3 random layers from available fact vectors
#             import random as _rand
#             available = list(sample_fact_vectors.keys())
#             inj_layers = _rand.sample(available, min(MAX_INJ_LAYERS, len(available)))
#             fracture_detected = True
#         elif profile and profile.fracture_layers and sample_fact_vectors:
#             inj_layers = []
#             for fl in profile.fracture_layers:
#                 for offset in [0, -1, 1]:
#                     candidate = fl + offset
#                     if candidate in sample_fact_vectors and candidate not in inj_layers:
#                         inj_layers.append(candidate)
#                     if len(inj_layers) >= MAX_INJ_LAYERS:
#                         break
#                 if len(inj_layers) >= MAX_INJ_LAYERS:
#                     break
#             if not inj_layers and sample_fact_vectors:
#                 fv_keys = sorted(sample_fact_vectors.keys())
#                 for fl in profile.fracture_layers:
#                     closest = min(fv_keys, key=lambda l: abs(l - fl))
#                     if closest not in inj_layers:
#                         inj_layers.append(closest)
#                     if len(inj_layers) >= MAX_INJ_LAYERS:
#                         break
#             fracture_detected = True
#         elif sample_fact_vectors:
#             inj_layers = [l for l in sample_fact_vectors.keys()
#                          if suppression_zone and suppression_zone[0] <= l <= suppression_zone[1]]
#             if not inj_layers:
#                 inj_layers = list(sample_fact_vectors.keys())[-MAX_INJ_LAYERS:]
#             else:
#                 inj_layers = inj_layers[:MAX_INJ_LAYERS]
#             fracture_detected = False
#         else:
#             inj_layers = []
#             fracture_detected = False

#         # Steered generation (residual injection + multi-token logit bias)
#         should_steer = (inj_layers and sample_fact_vectors) or ablation_mode == "no_fact_vector"
#         if should_steer:
#             steered_text, steered_prob, steered_rank, steered_ft = steered_generate(
#                 model, tokenizer, input_ids, gold_token_id,
#                 fact_vectors=sample_fact_vectors,
#                 injection_layers=inj_layers,
#                 alpha=alpha,
#                 gold_token_ids=gold_token_ids,
#                 ablation_mode=ablation_mode,
#             )
#         else:
#             steered_text = baseline_text
#             steered_prob = baseline_prob
#             steered_rank = baseline_rank
#             steered_ft = baseline_ft

#         result = InterventionResult(
#             sample_id=sample.id,
#             baseline_output=baseline_text,
#             baseline_gold_prob=baseline_prob,
#             baseline_gold_rank=baseline_rank,
#             baseline_first_token=baseline_ft,
#             fracture_detected=fracture_detected,
#             fracture_layers=profile.fracture_layers if profile else [],
#             max_curvature=profile.max_curvature if profile else 0.0,
#             steered_output=steered_text,
#             steered_gold_prob=steered_prob,
#             steered_gold_rank=steered_rank,
#             steered_first_token=steered_ft,
#             gold_first_token=gold_token_id,
#             recovery_success=(steered_rank < baseline_rank and steered_prob > baseline_prob),
#             prob_improvement=steered_prob - baseline_prob,
#         )
#         intervention_results.append(result)

#     # --- Aggregate ---
#     fracture_rate = fracture_count / max(len(curvature_profiles), 1)
#     recovery_count = sum(1 for r in intervention_results if r.recovery_success)
#     recovery_rate_val = recovery_count / max(len(intervention_results), 1)
#     avg_improvement = np.mean([r.prob_improvement for r in intervention_results]) if intervention_results else 0.0

#     if verbose:
#         print(f"\n[Phase 3 Complete]")
#         print(f"  Fracture detection rate: {fracture_rate:.1%}")
#         print(f"  Prob/Rank recovery rate: {recovery_rate_val:.1%}")
#         print(f"  Avg probability improvement: {avg_improvement:.6f}")
#         if intervention_results:
#             base_ft_acc = np.mean([
#                 1.0 if r.baseline_first_token == r.gold_first_token else 0.0
#                 for r in intervention_results
#             ])
#             steer_ft_acc = np.mean([
#                 1.0 if r.steered_first_token == r.gold_first_token else 0.0
#                 for r in intervention_results
#             ])
#             print(f"  First-token accuracy: baseline={base_ft_acc:.1%}, steered={steer_ft_acc:.1%}")
#             print(f"\n  Example interventions:")
#             for r in intervention_results[:3]:
#                 print(f"    Sample {r.sample_id}:")
#                 print(f"      Baseline: rank={r.baseline_gold_rank}, prob={r.baseline_gold_prob:.6f}, "
#                       f"output='{r.baseline_output[:60]}'")
#                 print(f"      Steered:  rank={r.steered_gold_rank}, prob={r.steered_gold_prob:.6f}, "
#                       f"output='{r.steered_output[:60]}'")
#                 print(f"      Fracture: {r.fracture_detected}, layers={r.fracture_layers}")

#     return Phase3Results(
#         curvature_profiles=curvature_profiles,
#         intervention_results=intervention_results,
#         fracture_detection_rate=fracture_rate,
#         intervention_recovery_rate=recovery_rate_val,
#         avg_prob_improvement=avg_improvement,
#         curvature_threshold=threshold,
#     )
