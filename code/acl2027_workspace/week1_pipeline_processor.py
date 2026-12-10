#!/usr/bin/env python3
"""
ACL 2027 Pipeline Processor: From real activations to property induction
Processes: Activations → Spectral Analysis → L-Theory Metrics → Predictions
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

# Add workspace to path
workspace_root = Path(__file__).resolve().parent
sys.path.insert(0, str(workspace_root))

from shared_code.activation_extractor import load_activations
from task2_spectral.real_activation_adapter import (
    RealActivationSpectralAnalyzer,
)
from task3_ltheory.real_activation_adapter import (
    RealActivationLTheoryQuantifier,
)
from task1_hierarchy.property_taxonomy import load_property_taxonomy


def process_activations_to_metrics(
    qwen_activation_path: str | Path,
    llama_activation_path: str | Path,
    property_taxonomy_path: str | Path,
    output_dir: str | Path = ".",
) -> Dict[str, Any]:
    """
    Full pipeline: Activations → Spectral → L-Theory → Predictions

    Args:
        qwen_activation_path: Path to Qwen extracted activations JSON
        llama_activation_path: Path to Llama extracted activations JSON
        property_taxonomy_path: Path to property taxonomy JSON
        output_dir: Where to save results

    Returns:
        Dictionary with complete analysis results
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PIPELINE PROCESSOR: Activations → Properties → Metrics → Predictions")
    print("=" * 70)

    # Step 1: Load data
    print("\n[STEP 1] Loading data...")
    try:
        qwen_acts = load_activations(qwen_activation_path)
        print(f"  ✓ Qwen activations: {len(qwen_acts)} layers")
    except Exception as e:
        print(f"  ✗ Failed to load Qwen: {e}")
        qwen_acts = {}

    try:
        llama_acts = load_activations(llama_activation_path)
        print(f"  ✓ Llama activations: {len(llama_acts)} layers")
    except Exception as e:
        print(f"  ✗ Failed to load Llama: {e}")
        llama_acts = {}

    try:
        taxonomy = load_property_taxonomy(property_taxonomy_path)
        print(f"  ✓ Property taxonomy loaded")
    except Exception as e:
        print(f"  ✗ Failed to load taxonomy: {e}")
        taxonomy = {"hierarchy": {"L1": [], "L2": [], "L3": []}}

    # Step 2: Spectral Analysis
    print("\n[STEP 2] Spectral Analysis...")
    spectral_signatures = {}
    spectral_results = {}

    for model_name, activations in [("qwen", qwen_acts), ("llama", llama_acts)]:
        if not activations:
            print(f"  ⊘ Skipping {model_name} (no activations)")
            continue

        try:
            analyzer = RealActivationSpectralAnalyzer()
            signatures = analyzer.analyze_batch(activations)
            spectral_signatures[model_name] = signatures
            spectral_results[model_name] = analyzer.get_signatures_dict()

            print(f"  ✓ {model_name.upper()}: {len(signatures)} layer signatures computed")

            # Print some details
            for layer_idx, sig in signatures.items():
                print(f"    Layer {layer_idx}: coherence={sig.phase_coherence:.3f}, clarity={sig.frequency_clarity}")
        except Exception as e:
            print(f"  ✗ {model_name} spectral analysis failed: {e}")
            import traceback
            traceback.print_exc()

    # Step 3: L-Theory Quantification
    print("\n[STEP 3] L-Theory Quantification...")
    ltheory_profiles = {}
    ltheory_results = {}

    try:
        quantifier = RealActivationLTheoryQuantifier()

        for model_name, signatures in spectral_signatures.items():
            profiles = quantifier.compute_batch(signatures)
            ltheory_profiles[model_name] = profiles
            ltheory_results[model_name] = quantifier.get_profiles_dict()

            print(f"  ✓ {model_name.upper()}: {len(profiles)} L-theory profiles computed")

            # Print summary
            if profiles:
                harmony_vals = [p.harmony for p in profiles.values()]
                sigma_vals = [p.sigma for p in profiles.values()]
                print(f"    Avg Harmony: {np.mean(harmony_vals):.3f}")
                print(f"    Avg Sigma: {np.mean(sigma_vals):.3f}")
    except Exception as e:
        print(f"  ✗ L-Theory quantification failed: {e}")
        import traceback
        traceback.print_exc()

    # Step 4: Model Comparison & Predictions
    print("\n[STEP 4] Model Comparison & Predictions...")
    comparison = {}
    model_profiles_dict = {}

    if len(ltheory_profiles) == 2:
        qwen_profiles = ltheory_profiles.get("qwen", {})
        llama_profiles = ltheory_profiles.get("llama", {})

        # Use new adapter's comparison method
        if qwen_profiles and llama_profiles:
            try:
                quantifier = RealActivationLTheoryQuantifier()
                comparison = quantifier.compare_models(qwen_profiles, llama_profiles)

                print(f"  ✓ Model comparison computed")

                # Extract key metrics
                coherence_gap = comparison.get("sigma_gap", 0)
                harmony_gap = comparison.get("harmony_gap", 0)

                print(f"    Sigma gap (type constraint): {coherence_gap:.3f}")
                print(f"    Harmony gap (rule consistency): {harmony_gap:.3f}")

                # Generate predictions based on metrics
                qwen_harmony = comparison.get("harmony_model1_mean", 0)
                llama_harmony = comparison.get("harmony_model2_mean", 0)

                predictions = {
                    "qwen_prediction": "Stable, rule-following ranking"
                    if qwen_harmony > 0.65
                    else "Variable, contextual ranking",
                    "llama_prediction": "Stable, rule-following ranking"
                    if llama_harmony > 0.65
                    else "Variable, prior-influenced ranking",
                    "qwen_harmony": float(qwen_harmony),
                    "llama_harmony": float(llama_harmony),
                }

                print(f"  ✓ Predictions generated")
                print(f"    Qwen: {predictions['qwen_prediction']}")
                print(f"    Llama: {predictions['llama_prediction']}")

                comparison.update(predictions)
            except Exception as e:
                print(f"  ✗ Model comparison failed: {e}")
                import traceback
                traceback.print_exc()

    # Step 5: Decision Gate Evaluation
    print("\n[STEP 5] Decision Gate Evaluation...")

    decision_gate = {
        "sigma_gap_threshold_met": comparison.get("sigma_gap", 0) >= 0.20,
        "harmony_gap_threshold_met": comparison.get("harmony_gap", 0) >= 0.15,
    }

    # Combined go decision
    decision_gate["go_decision"] = all(decision_gate.values())

    if decision_gate["go_decision"]:
        print("  🟢 GO DECISION")
        print("     - All thresholds met")
        print("     - Proceed to Week 3-4 deep spectral analysis")
    else:
        print("  🟡 YELLOW/🔴 NO-GO")
        print("     - Some thresholds not met")
        if not decision_gate.get("sigma_gap_threshold_met"):
            print(f"     - Sigma gap too low: {comparison.get('sigma_gap', 0):.3f} < 0.20")
        if not decision_gate.get("harmony_gap_threshold_met"):
            print(f"     - Harmony gap too low: {comparison.get('harmony_gap', 0):.3f} < 0.15")

    # Step 6: Save Results
    print("\n[STEP 6] Saving results...")

    results = {
        "timestamp": str(Path.cwd()),
        "spectral_analysis": spectral_results,
        "ltheory_metrics": ltheory_results,
        "model_comparison": comparison,
        "decision_gate": decision_gate,
    }

    output_path = output_dir / "pipeline_results_week1.json"
    with open(output_path, "w") as f:
        # Convert numpy types to native Python for JSON serialization
        json.dump(
            json.loads(json.dumps(results, default=str)),
            f,
            indent=2,
        )

    print(f"  ✓ Results saved to {output_path}")

    # Step 7: Report
    print("\n" + "=" * 70)
    print("WEEK 1 PIPELINE COMPLETE")
    print("=" * 70)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="ACL 2027 Pipeline: Process activations through full analysis"
    )
    parser.add_argument(
        "--qwen-activations",
        required=True,
        help="Path to Qwen activations JSON",
    )
    parser.add_argument(
        "--llama-activations",
        required=True,
        help="Path to Llama activations JSON",
    )
    parser.add_argument(
        "--taxonomy",
        default="/home/gbk/code/ToM/acl2027_workspace/task1_hierarchy/property_taxonomy.json",
        help="Path to property taxonomy",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/gbk/code/ToM/acl2027_workspace/shared_data",
        help="Output directory",
    )

    args = parser.parse_args()

    results = process_activations_to_metrics(
        qwen_activation_path=args.qwen_activations,
        llama_activation_path=args.llama_activations,
        property_taxonomy_path=args.taxonomy,
        output_dir=args.output_dir,
    )
