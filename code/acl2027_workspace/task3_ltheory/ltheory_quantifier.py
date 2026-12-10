"""
Task 3: L-Theory Quantification Framework
Quantify σ (staticization), κ (focus complexity), Acc (accessibility),
λ (extraction depth), h (harmony), Cons (conservativity)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple
from pathlib import Path
import json

@dataclass
class LTheoryMetrics:
    """L-Theory dimension metrics"""

    # L1: Type Constraints
    sigma: float  # Hierarchy depth ratio (0-1)
    kappa: float  # Focus complexity (count)

    # L2: Accessibility
    accessibility: float  # Explicit vs implicit ratio (0-1)
    lambda_: float  # Extraction difficulty (0-1)

    # L3: Rule Harmony
    harmony: float  # Rule consistency (0-1)
    conservativity: float  # Conservative extension (0-1)

    def to_dict(self):
        return {
            'sigma': self.sigma,
            'kappa': self.kappa,
            'accessibility': self.accessibility,
            'lambda': self.lambda_,
            'harmony': self.harmony,
            'conservativity': self.conservativity
        }

class LTheoryQuantifier:
    """Compute L-theory metrics for neuron clusters"""

    def __init__(self):
        self.results = {}

    # ========== L1: Type Constraints ==========

    def compute_sigma(self, hierarchy_depth: int, max_depth: int = 3) -> float:
        """
        Staticization ratio: how much constraint is encoded at type level?

        σ = actual_depth / max_possible_depth

        High σ: Constraints are type-checked early (good)
        Low σ: Constraints left to runtime (more flexibility)
        """
        return min(1.0, hierarchy_depth / max_depth)

    def compute_kappa(self, proof_tree_depth: int, branching_factor: float = 1.5) -> float:
        """
        Focus complexity: how many non-deterministic choices in proof?

        κ = branching_factor ^ proof_tree_depth

        Low κ: Focused proof search (few choices needed)
        High κ: Lots of backtracking (undirected search)
        """
        return branching_factor ** proof_tree_depth

    # ========== L2: Accessibility ==========

    def compute_accessibility(self, explicit_activation_ratio: float) -> float:
        """
        Accessibility: how explicit is the information?

        Acc = (explicit_info) / (explicit_info + implicit_info)

        High Acc: Information readily available in activations (good)
        Low Acc: Information buried in distributed representation
        """
        return max(0.0, min(1.0, explicit_activation_ratio))

    def compute_lambda(self,
                       layer_distance: int,
                       total_layers: int = 32,
                       activation_sparsity: float = 0.1) -> float:
        """
        Extraction depth: how hard to extract witness from representation?

        λ = (layer_distance / total_layers) * (1 - activation_sparsity)

        Low λ: Can extract easily from early layers
        High λ: Need to propagate through many layers
        """
        return (layer_distance / total_layers) * (1 - activation_sparsity)

    # ========== L3: Rule Harmony ==========

    def compute_harmony(self,
                        elimination_strength: float,  # 0-1: Does elimination follow introduction?
                        introduction_strength: float) -> float:
        """
        Rule harmony: Do elimination & introduction rules match?

        h = min(elim_strength, intro_strength) if both present

        Harmonious (h→1): Elimination perfectly recovers introduction
        Unsound (h<intro): Elimination too strong
        Incomplete (h<elim): Elimination too weak
        """
        if introduction_strength < 0.3:
            return 0.0  # No introduction rule
        if elimination_strength < 0.3:
            return 0.0  # No elimination rule

        # Both present: harmony is their minimum
        return min(elimination_strength, introduction_strength)

    def compute_conservativity(self,
                              old_rule_preservation: float,
                              new_rule_interference: float) -> float:
        """
        Conservativity: Does adding new rules break old ones?

        Cons = old_rule_preservation * (1 - new_rule_interference)

        Conservative (Cons→1): New rules don't interfere with existing
        Non-conservative: New rules create anomalies
        """
        return old_rule_preservation * (1 - new_rule_interference)

    # ========== Integration ==========

    def score_neuron_cluster(self,
                            cluster_name: str,
                            hierarchy_depth: int,
                            proof_depth: int,
                            explicit_ratio: float,
                            layer_dist: int,
                            elim_strength: float,
                            intro_strength: float,
                            old_preservation: float,
                            new_interference: float) -> LTheoryMetrics:
        """Compute all L-theory metrics for a neuron cluster"""

        return LTheoryMetrics(
            sigma=self.compute_sigma(hierarchy_depth),
            kappa=self.compute_kappa(proof_depth),
            accessibility=self.compute_accessibility(explicit_ratio),
            lambda_=self.compute_lambda(layer_dist),
            harmony=self.compute_harmony(elim_strength, intro_strength),
            conservativity=self.compute_conservativity(old_preservation, new_interference)
        )

    def create_scorecard(self, clusters: Dict[str, Dict]) -> pd.DataFrame:
        """
        Create L-Theory scorecard for all neuron clusters.

        clusters format:
        {
            'Type_Gate_Qwen': {
                'hierarchy_depth': 3,
                'proof_depth': 2,
                ...
            },
            ...
        }
        """
        rows = []

        for cluster_name, params in clusters.items():
            metrics = self.score_neuron_cluster(
                cluster_name=cluster_name,
                hierarchy_depth=params.get('hierarchy_depth', 1),
                proof_depth=params.get('proof_depth', 1),
                explicit_ratio=params.get('explicit_ratio', 0.5),
                layer_dist=params.get('layer_dist', 10),
                elim_strength=params.get('elim_strength', 0.7),
                intro_strength=params.get('intro_strength', 0.7),
                old_preservation=params.get('old_preservation', 0.9),
                new_interference=params.get('new_interference', 0.1)
            )

            row = {
                'cluster': cluster_name,
                'model': 'Qwen' if 'Qwen' in cluster_name else 'Llama',
                **metrics.to_dict(),
                'L1_score': (metrics.sigma + metrics.kappa/5) / 2,  # Normalized
                'L2_score': (metrics.accessibility + (1 - metrics.lambda_)) / 2,
                'L3_score': (metrics.harmony + metrics.conservativity) / 2
            }
            rows.append(row)

        return pd.DataFrame(rows)

    def generate_predictions(self, scorecard: pd.DataFrame) -> Dict:
        """
        Generate predictions about behavior based on L-theory metrics.

        Predictions:
        - Qwen should have: high σ, low κ, high Acc, low λ, high h, high Cons
        - Llama should have: low σ, high κ, low Acc, high λ, low h, low Cons
        """
        qwen = scorecard[scorecard['model'] == 'Qwen'].iloc[0] if len(scorecard[scorecard['model'] == 'Qwen']) > 0 else None
        llama = scorecard[scorecard['model'] == 'Llama'].iloc[0] if len(scorecard[scorecard['model'] == 'Llama']) > 0 else None

        predictions = {
            "qwen_pattern": {
                "sigma": "high (>0.7)" if qwen is not None and qwen['sigma'] > 0.7 else "low",
                "kappa": "low (<3)" if qwen is not None and qwen['kappa'] < 3 else "high",
                "accessibility": "high (>0.7)" if qwen is not None and qwen['accessibility'] > 0.7 else "low",
                "lambda": "low (<0.3)" if qwen is not None and qwen['lambda'] < 0.3 else "high",
                "harmony": "high (>0.7)" if qwen is not None and qwen['harmony'] > 0.7 else "low",
                "conservativity": "high (>0.7)" if qwen is not None and qwen['conservativity'] > 0.7 else "low"
            },
            "llama_pattern": {
                "sigma": "low (<0.5)" if llama is not None and llama['sigma'] < 0.5 else "high",
                "kappa": "high (>4)" if llama is not None and llama['kappa'] > 4 else "low",
                "accessibility": "low (<0.5)" if llama is not None and llama['accessibility'] < 0.5 else "high",
                "lambda": "high (>0.5)" if llama is not None and llama['lambda'] > 0.5 else "low",
                "harmony": "low (<0.5)" if llama is not None and llama['harmony'] < 0.5 else "high",
                "conservativity": "low (<0.5)" if llama is not None and llama['conservativity'] < 0.5 else "high"
            },
            "expected_behavioral_consequence": {
                "qwen": "Stable, rule-following source selection",
                "llama": "Variable, prior-influenced source selection"
            }
        }

        return predictions

def run_task3_pilot():
    """Quick pilot of L-theory quantification"""
    print("\n" + "="*60)
    print("TASK 3: L-THEORY QUANTIFICATION PILOT")
    print("="*60)

    quantifier = LTheoryQuantifier()

    # Define mock neuron clusters
    clusters = {
        "Type_Gate_Qwen": {
            "hierarchy_depth": 3,
            "proof_depth": 1,
            "explicit_ratio": 0.85,
            "layer_dist": 4,
            "elim_strength": 0.92,
            "intro_strength": 0.89,
            "old_preservation": 0.95,
            "new_interference": 0.08
        },
        "Type_Gate_Llama": {
            "hierarchy_depth": 1,
            "proof_depth": 2,
            "explicit_ratio": 0.52,
            "layer_dist": 12,
            "elim_strength": 0.64,
            "intro_strength": 0.60,
            "old_preservation": 0.80,
            "new_interference": 0.25
        },
        "Access_Level_Qwen": {
            "hierarchy_depth": 2,
            "proof_depth": 2,
            "explicit_ratio": 0.75,
            "layer_dist": 8,
            "elim_strength": 0.80,
            "intro_strength": 0.78,
            "old_preservation": 0.88,
            "new_interference": 0.15
        },
        "Access_Level_Llama": {
            "hierarchy_depth": 1,
            "proof_depth": 3,
            "explicit_ratio": 0.45,
            "layer_dist": 16,
            "elim_strength": 0.55,
            "intro_strength": 0.52,
            "old_preservation": 0.75,
            "new_interference": 0.35
        }
    }

    # Generate scorecard
    scorecard = quantifier.create_scorecard(clusters)

    # Print scorecard
    print("\n[L-THEORY SCORECARD]")
    print(scorecard.to_string(index=False))

    # Generate predictions
    predictions = quantifier.generate_predictions(scorecard)

    print("\n[BEHAVIORAL PREDICTIONS]")
    print(f"\nQwen pattern: {predictions['qwen_pattern']}")
    print(f"\nLlama pattern: {predictions['llama_pattern']}")
    print(f"\nExpected consequence: {predictions['expected_behavioral_consequence']}")

    # Save results
    output_path = Path(__file__).parent / "ltheory_scorecard.csv"
    scorecard.to_csv(output_path, index=False)
    print(f"\n✓ Scorecard saved to {output_path}")

    output_predictions = Path(__file__).parent / "ltheory_predictions.json"
    with open(output_predictions, 'w') as f:
        json.dump(predictions, f, indent=2)
    print(f"✓ Predictions saved to {output_predictions}")

    return scorecard, predictions

if __name__ == "__main__":
    scorecard, predictions = run_task3_pilot()
