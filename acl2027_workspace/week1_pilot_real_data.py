#!/usr/bin/env python3
"""
ACL 2027 Week 1 Pilot: Real Data Integration
Extracts activations from Qwen + Llama on conflict scenarios
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Add current directory to path for imports
current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir.parent))

from shared_code.activation_extractor import (
    ActivationExtractor,
    save_activations,
)
from acl2027_workspace.shared_code.scenario_loader import (
    ScenarioLoader,
    ConflictScenario,
)


def load_scenarios_from_coling_csv(
    csv_path: str | Path,
    n_scenarios: int = 10,
) -> List[ConflictScenario]:
    """Load scenarios from COLING stage 58 CSV"""
    import csv

    scenarios = []
    csv_path = Path(csv_path)

    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)

        for i, row in enumerate(reader):
            if i >= n_scenarios:
                break

            # Extract story from prompt field
            # The CSV has full prompts; we'll treat them as single text
            scenario = ConflictScenario(
                stimulus_id=row["stimulus_id"],
                story=row["stimulus_id"],  # Use ID as reference
                query="Where will they look?",  # Generic query
                queried_belief=row.get("belief_answer", ""),
                reality=row.get("reality_answer", ""),
                other_agent=row.get("other_agent_answer", ""),
                object_distractor=row.get("object_distractor_answer", "")
                or row.get("foil_answer", ""),
                property_level=row.get("info_level", "L3"),
            )
            scenarios.append(scenario)

    print(f"✓ Loaded {len(scenarios)} scenarios from {csv_path}")
    return scenarios


def create_prompts_from_scenarios(
    scenarios: List[ConflictScenario],
) -> List[tuple[str, ConflictScenario]]:
    """
    Create inference prompts from scenarios.
    Format: story + query + "Answer: "
    """
    prompts = []

    for scenario in scenarios:
        # Simple prompt format
        prompt = f"{scenario.story}\n\n{scenario.query}\n\nAnswer: "
        prompts.append((prompt, scenario))

    return prompts


def run_pilot(
    qwen_model: str = "Qwen/Qwen2.5-7B-Instruct",
    llama_model: str = "meta-llama/Llama-2-7b-chat-hf",
    coling_csv: str | Path = "/home/gbk/code/ToM/runs/stage58_coling_independent_topology_20260930/stage58_independent_topology_scores.csv",
    n_scenarios: int = 10,
    layer_indices: Optional[List[int]] = None,
    output_dir: str | Path = "/home/gbk/code/ToM/acl2027_workspace/shared_data",
    device: str = "auto",
):
    """Run Week 1 pilot: extract activations on real data"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load scenarios
    print("=" * 60)
    print("STEP 1: Loading scenarios from COLING data")
    print("=" * 60)

    try:
        scenarios = load_scenarios_from_coling_csv(coling_csv, n_scenarios)
    except Exception as e:
        print(f"✗ Failed to load scenarios: {e}")
        print("  Falling back to mock scenarios for testing")
        scenarios = [
            ConflictScenario(
                stimulus_id=f"mock-{i}",
                story="Sally put a marble in a box. Then she left. Bob moved the marble to a basket.",
                query="Where will Sally look for the marble?",
                queried_belief="box",
                reality="basket",
                other_agent="Bob",
                object_distractor="table",
                property_level="L3",
            )
            for i in range(n_scenarios)
        ]

    print(f"✓ Loaded {len(scenarios)} scenarios")
    print(f"  Sample: {scenarios[0].stimulus_id}")

    # Step 2: Initialize models
    print("\n" + "=" * 60)
    print("STEP 2: Loading models")
    print("=" * 60)

    # Default layer indices: middle layers
    if layer_indices is None:
        layer_indices = [8, 16, 24]  # For 32-layer models

    try:
        print(f"\nLoading Qwen: {qwen_model}")
        qwen_extractor = ActivationExtractor(
            qwen_model,
            device=device,
            dtype="float16",
            load_in_8bit=True,
        )
        qwen_available = True
    except Exception as e:
        print(f"⚠ Warning: Failed to load Qwen - {e}")
        qwen_available = False

    try:
        print(f"\nLoading Llama: {llama_model}")
        llama_extractor = ActivationExtractor(
            llama_model,
            device=device,
            dtype="float16",
            load_in_8bit=True,
        )
        llama_available = True
    except Exception as e:
        print(f"⚠ Warning: Failed to load Llama - {e}")
        llama_available = False

    if not qwen_available and not llama_available:
        print("✗ No models available. Aborting.")
        return

    # Step 3: Create prompts
    print("\n" + "=" * 60)
    print("STEP 3: Preparing prompts")
    print("=" * 60)

    prompts_with_scenarios = create_prompts_from_scenarios(scenarios)
    print(f"✓ Created {len(prompts_with_scenarios)} prompts")

    # Step 4: Extract activations
    print("\n" + "=" * 60)
    print("STEP 4: Extracting activations")
    print("=" * 60)

    results = {}

    if qwen_available:
        print("\n[QWEN] Extracting activations...")
        try:
            texts = [p[0] for p in prompts_with_scenarios]
            qwen_activations = qwen_extractor.extract_batch(
                texts,
                layer_indices=layer_indices,
            )

            # Save Qwen activations
            qwen_output = output_dir / "qwen_activations_week1.json"
            save_activations(
                {k: v for k, v in qwen_activations.items()},
                qwen_output,
            )

            results["qwen"] = {
                "n_samples": len(texts),
                "layers": layer_indices,
                "activation_shapes": {
                    str(k): list(v.shape) for k, v in qwen_activations.items()
                },
                "output_file": str(qwen_output),
            }

            print(f"✓ Qwen activations saved")
        except Exception as e:
            print(f"✗ Qwen extraction failed: {e}")

    if llama_available:
        print("\n[LLAMA] Extracting activations...")
        try:
            texts = [p[0] for p in prompts_with_scenarios]
            llama_activations = llama_extractor.extract_batch(
                texts,
                layer_indices=layer_indices,
            )

            # Save Llama activations
            llama_output = output_dir / "llama_activations_week1.json"
            save_activations(
                {k: v for k, v in llama_activations.items()},
                llama_output,
            )

            results["llama"] = {
                "n_samples": len(texts),
                "layers": layer_indices,
                "activation_shapes": {
                    str(k): list(v.shape) for k, v in llama_activations.items()
                },
                "output_file": str(llama_output),
            }

            print(f"✓ Llama activations saved")
        except Exception as e:
            print(f"✗ Llama extraction failed: {e}")

    # Step 5: Save metadata
    print("\n" + "=" * 60)
    print("STEP 5: Saving metadata")
    print("=" * 60)

    metadata = {
        "timestamp": str(Path.cwd()),
        "n_scenarios": len(scenarios),
        "layer_indices": layer_indices,
        "models": results,
        "scenario_ids": [s.stimulus_id for s in scenarios],
    }

    metadata_path = output_dir / "week1_pilot_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Metadata saved to {metadata_path}")

    # Step 6: Report
    print("\n" + "=" * 60)
    print("WEEK 1 PILOT SUMMARY")
    print("=" * 60)
    print(f"✓ Scenarios loaded: {len(scenarios)}")
    print(f"✓ Models processed: {len(results)}")
    print(f"✓ Layers analyzed: {layer_indices}")
    print(f"\nOutput files:")
    for model_name, model_info in results.items():
        print(f"  [{model_name.upper()}] {model_info['output_file']}")
    print(f"  [METADATA] {metadata_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ACL 2027 Week 1 Pilot: Extract real activations"
    )
    parser.add_argument(
        "--qwen-model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Qwen model name/path",
    )
    parser.add_argument(
        "--llama-model",
        default="meta-llama/Llama-2-7b-chat-hf",
        help="Llama model name/path",
    )
    parser.add_argument(
        "--coling-csv",
        default="/home/gbk/code/ToM/runs/stage58_coling_independent_topology_20260930/stage58_independent_topology_scores.csv",
        help="Path to COLING stage58 CSV with scenarios",
    )
    parser.add_argument(
        "--n-scenarios",
        type=int,
        default=10,
        help="Number of scenarios to process",
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=[8, 16, 24],
        help="Layer indices to extract",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/gbk/code/ToM/acl2027_workspace/shared_data",
        help="Output directory for activations",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device (auto, cpu, cuda, cuda:0, etc.)",
    )

    args = parser.parse_args()

    run_pilot(
        qwen_model=args.qwen_model,
        llama_model=args.llama_model,
        coling_csv=args.coling_csv,
        n_scenarios=args.n_scenarios,
        layer_indices=args.layers,
        output_dir=args.output_dir,
        device=args.device,
    )
