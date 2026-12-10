#!/usr/bin/env python3
"""
L-Theory Adapter for Real Activation Data
Bridges spectral signatures to L-theory metrics
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict, Any, List
import sys
from pathlib import Path

# Add workspace root to path for relative imports
workspace_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(workspace_root))

from task2_spectral.real_activation_adapter import SpectralSignature


@dataclass
class LTheoryProfile:
    """L-Theory quantification for a layer"""

    layer_idx: int
    sigma: float  # Type constraint staticization
    kappa: float  # Focus complexity
    accessibility: float  # Explicit vs implicit
    lambda_: float  # Extraction difficulty
    harmony: float  # Rule consistency
    conservativity: float  # Conservative extension

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


class RealActivationLTheoryQuantifier:
    """Convert spectral signatures to L-theory metrics"""

    def __init__(self):
        self.profiles: Dict[int, LTheoryProfile] = {}

    def compute_sigma(self, signature: SpectralSignature) -> float:
        """
        Type constraint staticization.
        Based on phase coherence: higher coherence = stronger type encoding.
        """
        # Map coherence (0-1) to sigma (0-1)
        # High coherence = consistent structure = good type encoding
        return float(signature.phase_coherence)

    def compute_kappa(self, signature: SpectralSignature) -> float:
        """
        Focus complexity.
        Based on number and spread of dominant frequencies.
        """
        # More dominant frequencies = higher complexity
        if len(signature.dominant_frequencies) == 0:
            return 0.0

        # Normalize by max possible complexity
        # Assume 3 dominant frequencies is baseline
        complexity = min(1.0, len(signature.dominant_frequencies) / 3.0)

        # Also account for frequency spread
        if len(signature.dominant_frequencies) > 1:
            freq_spread = np.std(signature.dominant_frequencies)
            # Higher spread = more distributed = higher complexity
            spread_factor = min(1.0, freq_spread / 0.3)
            complexity = 0.5 * complexity + 0.5 * spread_factor

        return float(complexity)

    def compute_accessibility(self, signature: SpectralSignature) -> float:
        """
        Accessibility: explicit vs implicit info ratio.
        Based on frequency clarity: clear signals = explicit info.
        """
        clarity_to_accessibility = {
            "clear": 0.85,
            "marginal": 0.55,
            "absent": 0.2,
        }
        base = clarity_to_accessibility.get(signature.frequency_clarity, 0.5)

        # Also factor in amplitude distribution variance
        amp_dist = signature.amplitude_distribution
        cv = amp_dist["std"] / (amp_dist["mean"] + 1e-6)  # Coefficient of variation
        # Lower CV = more uniform = more explicit
        variance_factor = max(0, 1.0 - cv)

        return float(0.7 * base + 0.3 * variance_factor)

    def compute_lambda(self, signature: SpectralSignature) -> float:
        """
        Extraction difficulty: difficulty of recovering properties from activations.
        Based on periodicity and coherence.
        """
        # Higher periodicity = easier to extract (repeating patterns)
        periodicity_factor = signature.periodicity_strength

        # Higher coherence = easier to extract (consistent structure)
        coherence_factor = signature.phase_coherence

        # Combined: extraction is easy when both are high
        lambda_ = 1.0 - (0.6 * periodicity_factor + 0.4 * coherence_factor)
        return float(max(0, min(1, lambda_)))

    def compute_harmony(self, signature: SpectralSignature) -> float:
        """
        Rule consistency: how consistent is the activation pattern.
        Based on phase coherence and periodicity.
        """
        # High coherence + high periodicity = consistent rules
        harmony = 0.6 * signature.phase_coherence + 0.4 * signature.periodicity_strength
        return float(min(1.0, harmony))

    def compute_conservativity(self, signature: SpectralSignature) -> float:
        """
        Conservative extension: how safely can we extend properties.
        Based on clarity and distribution uniformity.
        """
        clarity_to_conservativity = {
            "clear": 0.88,
            "marginal": 0.65,
            "absent": 0.35,
        }
        base = clarity_to_conservativity.get(signature.frequency_clarity, 0.5)

        # If distribution is uniform (low CV), more conservative
        amp_dist = signature.amplitude_distribution
        cv = amp_dist["std"] / (amp_dist["mean"] + 1e-6)
        uniformity = max(0, 1.0 - cv)

        return float(0.6 * base + 0.4 * uniformity)

    def compute_profile(self, signature: SpectralSignature) -> LTheoryProfile:
        """Compute full L-theory profile from spectral signature"""

        profile = LTheoryProfile(
            layer_idx=signature.layer_idx,
            sigma=self.compute_sigma(signature),
            kappa=self.compute_kappa(signature),
            accessibility=self.compute_accessibility(signature),
            lambda_=self.compute_lambda(signature),
            harmony=self.compute_harmony(signature),
            conservativity=self.compute_conservativity(signature),
        )

        self.profiles[signature.layer_idx] = profile
        return profile

    def compute_batch(
        self,
        signatures: Dict[int, SpectralSignature],
    ) -> Dict[int, LTheoryProfile]:
        """Compute profiles for all layer signatures"""

        results = {}
        for layer_idx, signature in signatures.items():
            results[layer_idx] = self.compute_profile(signature)

        return results

    def compare_models(
        self,
        model1_profiles: Dict[int, LTheoryProfile],
        model2_profiles: Dict[int, LTheoryProfile],
    ) -> Dict[str, Any]:
        """Compare L-theory profiles between models"""

        metrics_to_compare = [
            "sigma",
            "kappa",
            "accessibility",
            "lambda_",
            "harmony",
            "conservativity",
        ]

        comparison = {}

        for metric in metrics_to_compare:
            values1 = [
                getattr(p, metric) for p in model1_profiles.values()
            ]
            values2 = [
                getattr(p, metric) for p in model2_profiles.values()
            ]

            if values1 and values2:
                comparison[f"{metric}_gap"] = float(
                    np.mean(values1) - np.mean(values2)
                )
                comparison[f"{metric}_model1_mean"] = float(np.mean(values1))
                comparison[f"{metric}_model2_mean"] = float(np.mean(values2))

        return comparison

    def get_profiles_dict(self) -> Dict[int, Dict[str, float]]:
        """Get all profiles as serializable dict"""
        return {
            layer_idx: profile.to_dict()
            for layer_idx, profile in self.profiles.items()
        }
