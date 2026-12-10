#!/usr/bin/env python3
"""
Adapters for real activation data into Spectral Analysis
Bridges raw neuron activations to spectral signatures
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Any
from scipy import signal, fft as scipy_fft
from dataclasses import dataclass, asdict


@dataclass
class SpectralSignature:
    """Spectral characteristics of activation patterns"""

    layer_idx: int
    dominant_frequencies: List[float]
    phase_coherence: float
    frequency_clarity: str  # "clear", "marginal", "absent"
    amplitude_distribution: Dict[str, float]
    periodicity_strength: float


class RealActivationSpectralAnalyzer:
    """Analyzes real model activations for spectral signatures"""

    def __init__(self):
        self.signatures: Dict[int, SpectralSignature] = {}

    def analyze_layer_activations(
        self,
        activations: np.ndarray,
        layer_idx: int,
        n_fft: int = 256,
    ) -> SpectralSignature:
        """
        Analyze activations from a single layer.

        Args:
            activations: Shape (n_samples, hidden_dim)
            layer_idx: Layer index for tracking
            n_fft: FFT size

        Returns:
            SpectralSignature with frequency characteristics
        """

        # Step 1: Compute activation statistics across samples
        # Average over samples to get a single activation trajectory
        mean_activation = np.mean(activations, axis=0)  # (hidden_dim,)
        std_activation = np.std(activations, axis=0)

        # Step 2: Normalize
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = np.where(
                std_activation > 1e-6,
                (mean_activation - np.mean(mean_activation)) / std_activation,
                0,
            )

        # Step 3: Compute FFT
        fft_vals = scipy_fft.fft(normalized, n=n_fft)
        frequencies = scipy_fft.fftfreq(n_fft)[:n_fft // 2]
        amplitudes = np.abs(fft_vals[: n_fft // 2])

        # Step 4: Find dominant frequencies
        top_k = 3
        top_indices = np.argsort(amplitudes)[-top_k:][::-1]
        dominant_freqs = frequencies[top_indices].tolist()

        # Step 5: Compute phase coherence
        # Phase coherence = consistency of phase across frequency bins
        phase = np.angle(fft_vals[: n_fft // 2])
        phase_diff = np.diff(phase)
        phase_coherence = 1.0 - np.std(phase_diff) / np.pi  # Normalized to [0,1]
        phase_coherence = max(0, min(1, phase_coherence))

        # Step 6: Frequency clarity
        # If top frequency has high amplitude ratio, it's "clear"
        if len(amplitudes) > 0:
            top_amplitude = np.max(amplitudes)
            mean_amplitude = np.mean(amplitudes)
            if top_amplitude > 3 * mean_amplitude:
                clarity = "clear"
            elif top_amplitude > 1.5 * mean_amplitude:
                clarity = "marginal"
            else:
                clarity = "absent"
        else:
            clarity = "absent"

        # Step 7: Amplitude distribution (statistics)
        amplitude_distribution = {
            "mean": float(np.mean(amplitudes)),
            "std": float(np.std(amplitudes)),
            "max": float(np.max(amplitudes)),
            "min": float(np.min(amplitudes)),
        }

        # Step 8: Periodicity strength (autocorrelation at lag)
        autocorr = np.correlate(normalized, normalized, mode="full")
        autocorr = autocorr[len(autocorr) // 2 :]
        if len(autocorr) > 1:
            periodicity = float(autocorr[1] / autocorr[0])
        else:
            periodicity = 0.0

        signature = SpectralSignature(
            layer_idx=layer_idx,
            dominant_frequencies=dominant_freqs,
            phase_coherence=float(phase_coherence),
            frequency_clarity=clarity,
            amplitude_distribution=amplitude_distribution,
            periodicity_strength=max(0, min(1, periodicity)),
        )

        self.signatures[layer_idx] = signature
        return signature

    def analyze_batch(
        self,
        activations_dict: Dict[int, np.ndarray],
    ) -> Dict[int, SpectralSignature]:
        """
        Analyze activations from multiple layers.

        Args:
            activations_dict: Dict mapping layer_idx → activations array

        Returns:
            Dict of layer_idx → SpectralSignature
        """

        results = {}
        for layer_idx, activations in activations_dict.items():
            results[layer_idx] = self.analyze_layer_activations(activations, layer_idx)

        return results

    def compare_models(
        self,
        model1_signatures: Dict[int, SpectralSignature],
        model2_signatures: Dict[int, SpectralSignature],
    ) -> Dict[str, Any]:
        """
        Compare spectral signatures between two models.

        Args:
            model1_signatures: Dict of signatures for model 1
            model2_signatures: Dict of signatures for model 2

        Returns:
            Comparison metrics
        """

        # Collect coherence values
        coherences1 = [s.phase_coherence for s in model1_signatures.values()]
        coherences2 = [s.phase_coherence for s in model2_signatures.values()]

        comparison = {
            "model1_mean_coherence": float(np.mean(coherences1)) if coherences1 else 0,
            "model2_mean_coherence": float(np.mean(coherences2)) if coherences2 else 0,
            "coherence_gap": float(np.mean(coherences1) - np.mean(coherences2))
            if coherences1 and coherences2
            else 0,
            "model1_clarity_distribution": {
                c: sum(
                    1
                    for s in model1_signatures.values()
                    if s.frequency_clarity == c
                )
                for c in ["clear", "marginal", "absent"]
            },
            "model2_clarity_distribution": {
                c: sum(
                    1
                    for s in model2_signatures.values()
                    if s.frequency_clarity == c
                )
                for c in ["clear", "marginal", "absent"]
            },
        }

        return comparison

    def get_signatures_dict(self) -> Dict[int, Dict[str, Any]]:
        """Get all signatures as serializable dict"""
        return {
            layer_idx: asdict(sig) for layer_idx, sig in self.signatures.items()
        }
