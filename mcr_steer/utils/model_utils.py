"""
Model loading and hook utilities for mechanistic analysis.
Provides functions to load models, register forward hooks for
extracting intermediate hidden states, and access the unembedding matrix.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Optional, Tuple, Callable
from contextlib import contextmanager


def load_model_and_tokenizer(
    model_name: str,
    device: str = "cuda",
    dtype: str = "float16",
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load a causal LM and its tokenizer."""
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype, torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device if device == "auto" else None,
        trust_remote_code=True,
    )
    if device != "auto":
        model = model.to(device)
    model.eval()

    return model, tokenizer


def get_model_layers(model: AutoModelForCausalLM) -> nn.ModuleList:
    """Get the list of transformer layers from a model (handles different architectures)."""
    if hasattr(model, "model"):
        inner = model.model
    elif hasattr(model, "transformer"):
        inner = model.transformer
    else:
        raise ValueError(f"Unknown model architecture: {type(model)}")

    if hasattr(inner, "layers"):
        return inner.layers
    elif hasattr(inner, "h"):
        return inner.h
    else:
        raise ValueError(f"Cannot find layers in: {type(inner)}")


def get_lm_head(model: AutoModelForCausalLM) -> nn.Module:
    """Get the language model head (unembedding)."""
    if hasattr(model, "lm_head"):
        return model.lm_head
    elif hasattr(model, "output"):
        return model.output
    else:
        raise ValueError(f"Cannot find lm_head in: {type(model)}")


def get_layer_norm(model: AutoModelForCausalLM) -> Optional[nn.Module]:
    """Get the final layer norm before the LM head."""
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    elif hasattr(model, "model") and hasattr(model.model, "final_layernorm"):
        return model.model.final_layernorm
    elif hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    return None


def get_num_layers(model: AutoModelForCausalLM) -> int:
    """Get total number of transformer layers."""
    return len(get_model_layers(model))


class HiddenStateCapture:
    """
    Context manager to capture hidden states at specified layers during forward pass.

    Usage:
        capture = HiddenStateCapture(model, layers=[0, 8, 16, 24, 31])
        with capture:
            outputs = model(**inputs)
        hidden_states = capture.get_states()  # dict: layer_idx -> tensor
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        layers: Optional[List[int]] = None,
        capture_input: bool = False,
    ):
        self.model = model
        self.model_layers = get_model_layers(model)
        self.num_layers = len(self.model_layers)
        self.layers = layers if layers is not None else list(range(self.num_layers))
        self.capture_input = capture_input
        self._states: Dict[int, torch.Tensor] = {}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def _make_hook(self, layer_idx: int) -> Callable:
        def hook_fn(module, input, output):
            if self.capture_input:
                # input is a tuple, first element is hidden state
                self._states[layer_idx] = input[0].detach().clone()
            else:
                # output can be a tuple (hidden_state, ...) or just hidden_state
                if isinstance(output, tuple):
                    self._states[layer_idx] = output[0].detach().clone()
                else:
                    self._states[layer_idx] = output.detach().clone()
        return hook_fn

    def __enter__(self):
        self._states.clear()
        for layer_idx in self.layers:
            if 0 <= layer_idx < self.num_layers:
                hook = self.model_layers[layer_idx].register_forward_hook(
                    self._make_hook(layer_idx)
                )
                self._hooks.append(hook)
        return self

    def __exit__(self, *args):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def get_states(self) -> Dict[int, torch.Tensor]:
        return self._states


class ActivationPatcher:
    """
    Patches activations at specified layers during forward pass.
    Used for causal intervention experiments.

    Usage:
        patcher = ActivationPatcher(model)
        patcher.set_patch(layer=24, position=-1, value=clean_activation)
        with patcher:
            outputs = model(**corrupted_inputs)
        patcher.clear()
    """

    def __init__(self, model: AutoModelForCausalLM):
        self.model = model
        self.model_layers = get_model_layers(model)
        self.num_layers = len(self.model_layers)
        self._patches: Dict[int, Dict] = {}  # layer -> {position, value, component}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def set_patch(
        self,
        layer: int,
        position: int,
        value: torch.Tensor,
        component: str = "residual",
    ):
        """
        Set a patch to inject at a specific layer and position.
        component: "residual" (post-layer output), "mlp", "attn"
        """
        self._patches[layer] = {
            "position": position,
            "value": value,
            "component": component,
        }

    def clear(self):
        self._patches.clear()

    def _make_patch_hook(self, layer_idx: int) -> Callable:
        patch_info = self._patches[layer_idx]

        def hook_fn(module, input, output):
            pos = patch_info["position"]
            val = patch_info["value"]
            if isinstance(output, tuple):
                hidden = output[0]
                hidden[:, pos, :] = val.to(hidden.device, hidden.dtype)
                return (hidden,) + output[1:]
            else:
                output[:, pos, :] = val.to(output.device, output.dtype)
                return output

        return hook_fn

    def __enter__(self):
        for layer_idx in self._patches:
            if 0 <= layer_idx < self.num_layers:
                hook = self.model_layers[layer_idx].register_forward_hook(
                    self._make_patch_hook(layer_idx)
                )
                self._hooks.append(hook)
        return self

    def __exit__(self, *args):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


class ResidualStreamInjector:
    """
    Injects a fact vector into the residual stream at specified layers.
    This is the core intervention mechanism for Phase 3 (MCR-Steer).

    The injection happens additively: h' = h + alpha * fact_vector
    """

    def __init__(self, model: AutoModelForCausalLM):
        self.model = model
        self.model_layers = get_model_layers(model)
        self.num_layers = len(self.model_layers)
        self._injections: Dict[int, Dict] = {}
        self._hooks: List[torch.utils.hooks.RemovableHook] = []

    def set_injection(
        self,
        layer: int,
        position: int,
        fact_vector: torch.Tensor,
        alpha: float = 1.5,
    ):
        self._injections[layer] = {
            "position": position,
            "fact_vector": fact_vector,
            "alpha": alpha,
        }

    def clear(self):
        self._injections.clear()

    def _make_injection_hook(self, layer_idx: int) -> Callable:
        inj = self._injections[layer_idx]

        def hook_fn(module, input, output):
            pos = inj["position"]
            fv = inj["fact_vector"].to(output[0].device if isinstance(output, tuple) else output.device)
            alpha = inj["alpha"]

            if isinstance(output, tuple):
                hidden = output[0]
                hidden[:, pos, :] = hidden[:, pos, :] + alpha * fv.to(hidden.dtype)
                return (hidden,) + output[1:]
            else:
                output[:, pos, :] = output[:, pos, :] + alpha * fv.to(output.dtype)
                return output

        return hook_fn

    def __enter__(self):
        for layer_idx in self._injections:
            if 0 <= layer_idx < self.num_layers:
                hook = self.model_layers[layer_idx].register_forward_hook(
                    self._make_injection_hook(layer_idx)
                )
                self._hooks.append(hook)
        return self

    def __exit__(self, *args):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
