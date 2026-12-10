#!/usr/bin/env python3
"""
Activation Extraction Module for ACL 2027 Research
Extracts hidden activations from model layers for property induction analysis
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ActivationHook:
    """Records activation at a specific layer"""
    layer_idx: int
    layer_name: str
    activation: Optional[torch.Tensor] = None

    def clear(self):
        """Clear stored activation"""
        self.activation = None


class ActivationExtractor:
    """
    Extracts and stores activations from transformer models at specified layers.

    Strategy:
    1. Register forward hooks on intermediate layers
    2. Run inference on stimuli
    3. Collect activations for later analysis (spectral + L-theory)
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        dtype: str = "auto",
        load_in_8bit: bool = False,
        load_in_4bit: bool = False,
    ):
        """Initialize model and tokenizer"""
        self.model_name = model_name
        self.device = device
        self.dtype = dtype

        print(f"Loading model: {model_name}")

        # Parse dtype
        torch_dtype = torch.float32
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "auto":
            torch_dtype = "auto"

        # Load model
        quantization_kwargs = {}
        if load_in_8bit:
            quantization_kwargs["load_in_8bit"] = True
        if load_in_4bit:
            quantization_kwargs["load_in_4bit"] = True

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            **quantization_kwargs,
            device_map=device if device == "auto" else None,
        )

        if device != "auto" and device != "cpu":
            self.model = self.model.to(device)

        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Identify model architecture
        self._identify_architecture()

        self.hooks: Dict[int, ActivationHook] = {}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

        print(f"✓ Model loaded. Architecture: {self.architecture}, {self.n_layers} layers")

    def _identify_architecture(self):
        """Identify model type and layer structure"""
        config = self.model.config

        if "gpt2" in self.model_name.lower() or hasattr(config, "n_layer"):
            self.architecture = "gpt2"
            self.n_layers = config.n_layer
            self.hidden_size = config.hidden_size
        elif "qwen" in self.model_name.lower() or hasattr(config, "num_hidden_layers"):
            self.architecture = "qwen"
            self.n_layers = config.num_hidden_layers
            self.hidden_size = config.hidden_size
        elif "llama" in self.model_name.lower():
            self.architecture = "llama"
            self.n_layers = config.num_hidden_layers
            self.hidden_size = config.hidden_size
        else:
            self.architecture = "unknown"
            self.n_layers = getattr(config, "num_hidden_layers", 32)
            self.hidden_size = getattr(config, "hidden_size", 768)

    def register_hooks(self, layer_indices: List[int]):
        """
        Register forward hooks on specified layers.

        Args:
            layer_indices: List of layer indices (0-indexed) to hook
        """
        # Clear old hooks
        self.remove_hooks()

        # Determine which module to hook based on architecture
        if self.architecture == "gpt2":
            base_module = self.model.transformer.h
        elif self.architecture == "qwen":
            base_module = self.model.model.layers
        elif self.architecture == "llama":
            base_module = self.model.model.layers
        else:
            base_module = self.model.model.layers

        for layer_idx in layer_indices:
            if layer_idx < 0 or layer_idx >= self.n_layers:
                raise ValueError(f"Layer index {layer_idx} out of range [0, {self.n_layers})")

            hook = ActivationHook(layer_idx=layer_idx, layer_name=f"layer_{layer_idx}")
            self.hooks[layer_idx] = hook

            def create_hook(h: ActivationHook):
                def forward_hook(module, input, output):
                    if isinstance(output, tuple):
                        h.activation = output[0].detach().cpu()
                    else:
                        h.activation = output.detach().cpu()
                return forward_hook

            handle = base_module[layer_idx].register_forward_hook(create_hook(hook))
            self.handles.append(handle)

        print(f"✓ Registered hooks on {len(layer_indices)} layers: {layer_indices}")

    def remove_hooks(self):
        """Remove all registered hooks"""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.hooks.clear()

    def extract_activations(
        self,
        text: str,
        target_position: Optional[int] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Run inference and extract activations at registered layers.

        Args:
            text: Input text to process
            target_position: If specified, extract activation at this token position
                           (defaults to last token)

        Returns:
            Dictionary mapping layer_idx → activation tensor
        """
        # Clear previous activations
        for hook in self.hooks.values():
            hook.clear()

        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt")
        input_ids = inputs["input_ids"]

        # Move to device
        if self.device != "cpu":
            input_ids = input_ids.to(self.device)

        # Forward pass
        with torch.no_grad():
            outputs = self.model(input_ids)

        # Collect activations
        result = {}
        for layer_idx, hook in self.hooks.items():
            if hook.activation is None:
                raise RuntimeError(f"Failed to capture activation at layer {layer_idx}")

            activation = hook.activation

            # Extract at target position (default: last token)
            if target_position is None:
                target_position = activation.shape[1] - 1

            # Shape: (batch_size, seq_len, hidden_size) → (hidden_size,)
            result[layer_idx] = activation[0, target_position, :].numpy()

        return result

    def extract_batch(
        self,
        texts: List[str],
        layer_indices: Optional[List[int]] = None,
    ) -> Dict[int, List[np.ndarray]]:
        """
        Extract activations for a batch of texts.

        Args:
            texts: List of input texts
            layer_indices: Layers to hook (defaults to middle layers)

        Returns:
            Dictionary mapping layer_idx → list of activation arrays
        """
        if layer_indices is None:
            # Default: middle layers (e.g., for 32-layer model: [8, 16, 24])
            layer_indices = [
                self.n_layers // 4,
                self.n_layers // 2,
                3 * self.n_layers // 4,
            ]

        self.register_hooks(layer_indices)

        batch_activations: Dict[int, List[np.ndarray]] = {
            idx: [] for idx in layer_indices
        }

        print(f"Extracting activations for {len(texts)} texts...")
        for i, text in enumerate(texts):
            if (i + 1) % 10 == 0:
                print(f"  Processed {i+1}/{len(texts)}")

            activations = self.extract_activations(text)
            for layer_idx, activation in activations.items():
                batch_activations[layer_idx].append(activation)

        self.remove_hooks()

        # Convert to arrays
        for layer_idx in batch_activations:
            batch_activations[layer_idx] = np.array(batch_activations[layer_idx])

        print(f"✓ Extracted activations: shape={batch_activations[layer_indices[0]].shape}")
        return batch_activations


def save_activations(
    activations: Dict[int, np.ndarray],
    output_path: str | Path,
):
    """Save extracted activations to disk"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy arrays to lists for JSON serialization
    serializable = {}
    for layer_idx, act_array in activations.items():
        serializable[str(layer_idx)] = {
            "shape": list(act_array.shape),
            "dtype": str(act_array.dtype),
            "data": act_array.flatten().tolist(),
        }

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)

    print(f"✓ Saved activations to {output_path}")


def load_activations(path: str | Path) -> Dict[int, np.ndarray]:
    """Load extracted activations from disk"""
    path = Path(path)

    with open(path) as f:
        data = json.load(f)

    activations = {}
    for layer_idx_str, info in data.items():
        layer_idx = int(layer_idx_str)
        arr = np.array(info["data"], dtype=np.float32)
        arr = arr.reshape(info["shape"])
        activations[layer_idx] = arr

    return activations
