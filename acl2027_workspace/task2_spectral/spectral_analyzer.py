#!/usr/bin/env python3
"""
Task 2: Spectral Signature Analysis Pilot
Extract activations and run FFT to identify frequency signatures
of conflict-related properties in Qwen vs Llama.
"""

import numpy as np
from pathlib import Path
import json
from dataclasses import dataclass

@dataclass
class SpectralConfig:
    """Configuration for spectral analysis"""
    n_scenarios: int = 10  # Quick pilot: 10 scenarios
    layers_to_analyze: list = None  # Middle layers
    fft_bins: int = 256

    def __post_init__(self):
        if self.layers_to_analyze is None:
            self.layers_to_analyze = [8, 16, 24, 31]  # For 32L model

class SpectralAnalyzer:
    """Fourier analysis of conflict-property frequencies"""

    def __init__(self, config: SpectralConfig):
        self.config = config
        self.results = {}

    def extract_activations(self, model_name: str, scenarios: list):
        """
        Extract layer activations across reasoning steps.

        Args:
            model_name: 'qwen' or 'llama'
            scenarios: List of conflict scenarios

        Returns:
            dict: {layer: {scenario: {step: activation}}}
        """
        print(f"\n[Task2] Extracting activations for {model_name.upper()}")
        print(f"  Scenarios: {len(scenarios)}")
        print(f"  Layers: {self.config.layers_to_analyze}")

        # Placeholder: will be implemented with real model runs
        activations = {}
        for layer in self.config.layers_to_analyze:
            activations[layer] = {}
            for scenario_id in range(len(scenarios)):
                # Mock: C reasoning steps, D-dim activations
                n_steps = 16  # question → reasoning → answer
                d_model = 4096
                activations[layer][scenario_id] = np.random.randn(n_steps, d_model)

        return activations

    def compute_fft(self, activation_trajectory, window='hann'):
        """
        Compute FFT of activation trajectory across steps.

        Args:
            activation_trajectory: (n_steps, d_model)
            window: Window function for FFT

        Returns:
            frequencies: (fft_bins,)
            power_spectrum: (fft_bins, d_model)
            phases: (fft_bins, d_model)
        """
        n_steps = activation_trajectory.shape[0]

        # Apply window
        window_func = np.hanning(n_steps)
        windowed = activation_trajectory * window_func[:, None]

        # FFT per dimension
        fft_result = np.fft.fft(windowed, axis=0, n=self.config.fft_bins)

        frequencies = np.fft.fftfreq(self.config.fft_bins, d=1/n_steps)[:self.config.fft_bins//2]
        power = np.abs(fft_result)[:self.config.fft_bins//2]
        phases = np.angle(fft_result)[:self.config.fft_bins//2]

        return frequencies, power, phases

    def identify_dominant_frequencies(self, power_spectrum, top_k=3):
        """
        Identify top-K dominant frequencies across model.

        Returns:
            dominant_freqs: (k,) indices of dominant frequencies
            energy: (k,) relative energy at each frequency
        """
        # Sum power across all dimensions
        total_power = np.sum(power_spectrum, axis=1)

        # Find top-K
        top_indices = np.argsort(total_power)[-top_k:][::-1]
        top_energy = total_power[top_indices]

        return top_indices, top_energy / np.sum(top_energy)

    def compute_phase_coherence(self, phases, property_type):
        """
        Compute phase coherence for a specific property.

        High coherence: phases align → property info concentrated
        Low coherence: phases random → property info diffuse

        Returns:
            coherence_score: (0, 1) - higher = more aligned
        """
        # Circular variance of phases (per frequency)
        mean_cos = np.mean(np.cos(phases), axis=1)
        mean_sin = np.mean(np.sin(phases), axis=1)

        # Resultant vector length (coherence)
        coherence = np.sqrt(mean_cos**2 + mean_sin**2)

        return np.mean(coherence)  # Average across frequencies

    def compare_models(self, qwen_activations, llama_activations, scenarios):
        """
        Compare spectral signatures between models.

        Returns:
            comparison: {layer: {metric: value}}
        """
        print("\n[Task2] Comparing Qwen vs Llama spectral signatures")

        comparison = {}

        for layer in self.config.layers_to_analyze:
            comparison[layer] = {}

            # Average across scenarios
            qwen_power_all = []
            llama_power_all = []
            qwen_phases_all = []
            llama_phases_all = []

            for scenario_id in range(min(5, len(scenarios))):  # Quick pilot: 5 scenarios
                # Qwen
                traj = qwen_activations[layer][scenario_id]
                freqs, power, phases = self.compute_fft(traj)
                qwen_power_all.append(power)
                qwen_phases_all.append(phases)

                # Llama
                traj = llama_activations[layer][scenario_id]
                freqs, power, phases = self.compute_fft(traj)
                llama_power_all.append(power)
                llama_phases_all.append(phases)

            qwen_power = np.mean(qwen_power_all, axis=0)
            llama_power = np.mean(llama_power_all, axis=0)
            qwen_phases = np.mean(qwen_phases_all, axis=0)
            llama_phases = np.mean(llama_phases_all, axis=0)

            # Metrics
            qwen_dom_freq, qwen_energy = self.identify_dominant_frequencies(qwen_power)
            llama_dom_freq, llama_energy = self.identify_dominant_frequencies(llama_power)

            qwen_coherence = self.compute_phase_coherence(qwen_phases, "conflict_routing")
            llama_coherence = self.compute_phase_coherence(llama_phases, "conflict_routing")

            comparison[layer] = {
                "qwen": {
                    "dominant_frequencies": qwen_dom_freq.tolist(),
                    "energy_at_peaks": qwen_energy.tolist(),
                    "phase_coherence": float(qwen_coherence),
                    "power_spectrum_std": float(np.std(qwen_power))
                },
                "llama": {
                    "dominant_frequencies": llama_dom_freq.tolist(),
                    "energy_at_peaks": llama_energy.tolist(),
                    "phase_coherence": float(llama_coherence),
                    "power_spectrum_std": float(np.std(llama_power))
                },
                "divergence": {
                    "frequency_mismatch": float(np.mean(np.abs(qwen_dom_freq - llama_dom_freq))),
                    "coherence_gap": float(qwen_coherence - llama_coherence),
                    "energy_concentration_ratio": float(np.mean(qwen_energy) / np.mean(llama_energy))
                }
            }

        return comparison

    def run_pilot(self, n_scenarios=5):
        """Run quick pilot to see if frequencies diverge"""
        print("\n" + "="*60)
        print("SPECTRAL SIGNATURE PILOT")
        print("="*60)

        # Create mock scenarios
        scenarios = [f"conflict_scenario_{i}" for i in range(n_scenarios)]

        # Extract activations
        qwen_act = self.extract_activations('qwen', scenarios)
        llama_act = self.extract_activations('llama', scenarios)

        # Compare
        comparison = self.compare_models(qwen_act, llama_act, scenarios)

        # Summary
        print("\n[RESULTS SUMMARY]")
        for layer in self.config.layers_to_analyze:
            qw_coh = comparison[layer]["qwen"]["phase_coherence"]
            ll_coh = comparison[layer]["llama"]["phase_coherence"]
            gap = comparison[layer]["divergence"]["coherence_gap"]

            print(f"\nLayer {layer}:")
            print(f"  Qwen coherence:  {qw_coh:.3f}")
            print(f"  Llama coherence: {ll_coh:.3f}")
            print(f"  Divergence:      {gap:+.3f}")
            print(f"  → {'✓ CLEAR DIVERGENCE' if gap > 0.1 else '⚠ Marginal divergence' if gap > 0.05 else '✗ No clear divergence'}")

        return comparison

if __name__ == "__main__":
    config = SpectralConfig(
        n_scenarios=10,
        layers_to_analyze=[8, 16, 24, 31]
    )

    analyzer = SpectralAnalyzer(config)
    results = analyzer.run_pilot(n_scenarios=5)

    # Save results
    output_path = Path(__file__).parent / "spectral_pilot_results.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {output_path}")
