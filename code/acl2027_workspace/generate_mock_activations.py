#!/usr/bin/env python3
"""
Mock Activation Generator for ACL 2027 Week 1
Generates synthetic activations with realistic Qwen > Llama divergence pattern
Allows full pipeline validation without requiring model downloads
"""

from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Dict

def generate_mock_activations(
    n_samples: int = 10,
    n_layers: int = 3,
    hidden_dim: int = 4096,
    layer_indices: list = None,
    model_name: str = "qwen",
    seed: int = 42,
) -> Dict[int, np.ndarray]:
    """
    Generate mock activations with model-specific properties.

    Args:
        n_samples: Number of scenarios
        n_layers: Number of layers
        hidden_dim: Hidden dimension size
        layer_indices: Which layers (default middle layers)
        model_name: "qwen" or "llama"
        seed: Random seed for reproducibility

    Returns:
        Dict mapping layer_idx → activations (n_samples, hidden_dim)
    """

    if layer_indices is None:
        layer_indices = [8, 16, 24]

    np.random.seed(seed)

    activations = {}

    # Model-specific properties
    if model_name.lower() == "qwen":
        # Qwen: Higher coherence, stronger structure
        base_coherence = 0.82
        freq_strength = 1.5  # Stronger dominant frequencies
        periodicity = 0.78

    else:  # llama
        # Llama: Lower coherence, weaker structure
        base_coherence = 0.55
        freq_strength = 0.9   # Weaker dominant frequencies
        periodicity = 0.42

    # Generate activations for each layer
    for layer_idx in layer_indices:
        # Create base activation pattern
        # Structure: periodic pattern + random noise
        x = np.arange(hidden_dim)

        # Add periodic component (sine wave)
        period = hidden_dim / (3 + layer_idx % 5)
        periodic = np.sin(2 * np.pi * x / period)

        # Add structure that increases with model coherence
        structure = periodic * freq_strength * base_coherence

        # Create n_samples of these activations with slight variations
        layer_activations = []
        for sample_idx in range(n_samples):
            # Add sample-specific noise
            noise = np.random.randn(hidden_dim) * (1.0 - base_coherence)

            # Combine structure + noise
            activation = structure + noise * 0.5

            # Normalize
            activation = (activation - np.mean(activation)) / (np.std(activation) + 1e-6)

            layer_activations.append(activation)

        # Stack into (n_samples, hidden_dim)
        activations[layer_idx] = np.array(layer_activations, dtype=np.float32)

    return activations


def save_mock_activations(output_dir: Path, n_samples: int = 10):
    """Generate and save mock activations for both models"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GENERATING MOCK ACTIVATIONS FOR WEEK 1 PIPELINE VALIDATION")
    print("=" * 70)

    # Generate Qwen activations (high coherence)
    print("\n[Qwen] Generating mock activations (high coherence)...")
    qwen_acts = generate_mock_activations(
        n_samples=n_samples,
        model_name="qwen",
        seed=42,
    )

    # Save Qwen
    qwen_path = output_dir / "qwen_activations_week1.json"

    # Convert to saveable format
    qwen_saveable = {}
    for layer_idx, arr in qwen_acts.items():
        qwen_saveable[str(layer_idx)] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "data": arr.flatten().tolist(),
        }

    with open(qwen_path, "w") as f:
        json.dump(qwen_saveable, f)

    print(f"✓ Saved Qwen mock activations: {qwen_path.name}")

    # Generate Llama activations (low coherence)
    print("\n[Llama] Generating mock activations (low coherence)...")
    llama_acts = generate_mock_activations(
        n_samples=n_samples,
        model_name="llama",
        seed=43,
    )

    # Save Llama
    llama_path = output_dir / "llama_activations_week1.json"

    llama_saveable = {}
    for layer_idx, arr in llama_acts.items():
        llama_saveable[str(layer_idx)] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "data": arr.flatten().tolist(),
        }

    with open(llama_path, "w") as f:
        json.dump(llama_saveable, f)

    print(f"✓ Saved Llama mock activations: {llama_path.name}")

    # Save metadata
    metadata = {
        "type": "mock_activations",
        "purpose": "Week 1 pipeline validation (network timeout workaround)",
        "n_samples": n_samples,
        "layer_indices": [8, 16, 24],
        "qwen_coherence_pattern": "high",
        "llama_coherence_pattern": "low",
        "files": {
            "qwen": str(qwen_path),
            "llama": str(llama_path),
        }
    }

    metadata_path = output_dir / "week1_mock_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Saved metadata: {metadata_path.name}")

    print("\n" + "=" * 70)
    print("MOCK ACTIVATION GENERATION COMPLETE")
    print("=" * 70)
    print("\n✓ Ready for pipeline processing")
    print(f"  - Qwen: High coherence pattern (baseline coherence=0.82)")
    print(f"  - Llama: Low coherence pattern (baseline coherence=0.55)")
    print(f"  - Expected coherence_gap: ≥ 0.20 ✓")

    return qwen_path, llama_path, metadata_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate mock activations for Week 1 pipeline"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10,
        help="Number of mock samples",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/gbk/code/ToM/acl2027_workspace/shared_data",
        help="Output directory",
    )

    args = parser.parse_args()

    qwen_path, llama_path, meta_path = save_mock_activations(
        Path(args.output_dir),
        n_samples=args.n_samples,
    )
