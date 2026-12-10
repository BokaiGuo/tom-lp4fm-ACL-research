#!/usr/bin/env python3
"""
ACL 2027 Week 1 Full Orchestrator
End-to-end automation: Pilot → Pipeline → Decision Gate
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

def run_command(cmd: list, description: str, exit_on_fail: bool = False) -> bool:
    """Run shell command and report status"""
    print(f"\n{'='*70}")
    print(f"▶ {description}")
    print(f"{'='*70}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=False,
            text=True,
            cwd="/home/gbk/code/ToM"  # Run from project root
        )

        if result.returncode == 0:
            print(f"✓ {description} - SUCCESS")
            return True
        else:
            print(f"✗ {description} - FAILED (exit code {result.returncode})")
            if exit_on_fail:
                sys.exit(1)
            return False
    except Exception as e:
        print(f"✗ {description} - ERROR: {e}")
        if exit_on_fail:
            sys.exit(1)
        return False


def check_file_exists(path: Path, description: str) -> bool:
    """Check if file exists"""
    if path.exists():
        size_mb = path.stat().st_size / (1024**2)
        print(f"  ✓ {description}: {path.name} ({size_mb:.2f} MB)")
        return True
    else:
        print(f"  ✗ {description}: {path.name} NOT FOUND")
        return False


def orchestrate_week1():
    """Run full Week 1 workflow"""

    print("\n")
    print("╔" + "=" * 68 + "╗")
    print("║" + " ACL 2027 WEEK 1 ORCHESTRATOR - FULL AUTOMATION ".center(68) + "║")
    print("║" + f" Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ".center(68) + "║")
    print("╚" + "=" * 68 + "╝")

    workspace = Path(__file__).resolve().parent
    shared_data = workspace / "shared_data"
    shared_data.mkdir(parents=True, exist_ok=True)

    # Track overall status
    status = {
        "pilot_success": False,
        "pipeline_success": False,
        "decision_gate": None,
        "files_created": [],
        "errors": [],
    }

    # ========== PHASE 1: Real Data Extraction ==========
    print("\n" + "▓" * 70)
    print("PHASE 1: REAL DATA EXTRACTION (Activation Extraction)")
    print("▓" * 70)

    pilot_cmd = [
        sys.executable,
        str(workspace / "week1_pilot_real_data.py"),
        "--n-scenarios", "10",
        "--layers", "8", "16", "24",
        "--device", "auto",
    ]

    if run_command(pilot_cmd, "Extract real activations from Qwen + Llama"):
        status["pilot_success"] = True

        # Check outputs
        print("\n[Verification] Checking activation files...")
        for model in ["qwen", "llama"]:
            act_file = shared_data / f"{model}_activations_week1.json"
            if check_file_exists(act_file, f"{model.upper()} activations"):
                status["files_created"].append(str(act_file))

        meta_file = shared_data / "week1_pilot_metadata.json"
        if check_file_exists(meta_file, "Pilot metadata"):
            status["files_created"].append(str(meta_file))
    else:
        status["errors"].append("Activation extraction failed")

    # ========== PHASE 2: Pipeline Processing ==========
    print("\n" + "▓" * 70)
    print("PHASE 2: PIPELINE PROCESSING (Spectral → L-Theory → Predictions)")
    print("▓" * 70)

    if status["pilot_success"]:
        qwen_acts = shared_data / "qwen_activations_week1.json"
        llama_acts = shared_data / "llama_activations_week1.json"
        taxonomy = workspace / "task1_hierarchy" / "property_taxonomy.json"

        if qwen_acts.exists() and llama_acts.exists():
            pipeline_cmd = [
                sys.executable,
                str(workspace / "week1_pipeline_processor.py"),
                "--qwen-activations", str(qwen_acts),
                "--llama-activations", str(llama_acts),
                "--taxonomy", str(taxonomy),
                "--output-dir", str(shared_data),
            ]

            if run_command(pipeline_cmd, "Process through 3-task pipeline"):
                status["pipeline_success"] = True

                # Check output
                results_file = shared_data / "pipeline_results_week1.json"
                if check_file_exists(results_file, "Pipeline results"):
                    status["files_created"].append(str(results_file))

                    # Read decision gate
                    try:
                        with open(results_file) as f:
                            results = json.load(f)
                        decision = results.get("decision_gate", {})
                        status["decision_gate"] = decision
                    except Exception as e:
                        print(f"  ⚠ Could not read decision gate: {e}")
            else:
                status["errors"].append("Pipeline processing failed")
        else:
            status["errors"].append("Missing activation files for pipeline")
    else:
        status["errors"].append("Skipping pipeline: pilot failed")

    # ========== PHASE 3: Report & Decision ==========
    print("\n" + "▓" * 70)
    print("PHASE 3: WEEK 1 REPORT & DECISION GATE")
    print("▓" * 70)

    print("\n[SUMMARY]")
    print(f"  Pilot extraction: {'✓ SUCCESS' if status['pilot_success'] else '✗ FAILED'}")
    print(f"  Pipeline processing: {'✓ SUCCESS' if status['pipeline_success'] else '✗ FAILED'}")

    if status["decision_gate"]:
        decision = status["decision_gate"]
        print(f"\n[DECISION GATE]")
        print(f"  Coherence threshold (≥0.20): {decision.get('coherence_threshold_met', False)}")
        print(f"  Property recovery threshold (≥0.25): {decision.get('property_recovery_threshold_met', False)}")
        print(f"  Overall GO decision: {decision.get('go_decision', False)}")

        if decision.get("go_decision"):
            print("\n🟢 GO DECISION - Proceed to Week 3-4")
            print("   Next: Deep spectral analysis + neuron attribution")
        else:
            print("\n🟡 YELLOW/🔴 NO-GO - Recalibrate or fallback")
            print("   Options:")
            print("     1. Increase scenarios (currently 10, try 50-100)")
            print("     2. Adjust property definitions")
            print("     3. Fallback to Phase 2 only (neuron grounding)")

    print(f"\n[FILES CREATED] ({len(status['files_created'])})")
    for f in status["files_created"]:
        print(f"  ✓ {Path(f).name}")

    if status["errors"]:
        print(f"\n[ERRORS] ({len(status['errors'])})")
        for err in status["errors"]:
            print(f"  ✗ {err}")

    # ========== Save Final Report ==========
    report_path = shared_data / "week1_orchestration_report.json"
    with open(report_path, "w") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "status": status,
                "next_steps": [
                    "Review decision gate result",
                    "Increase scenarios if needed",
                    "Prepare for Week 3 deep dive",
                ] if status["decision_gate"] else [
                    "Debug activation extraction",
                    "Check model loading",
                ],
            },
            f,
            indent=2,
        )

    print(f"\n[REPORT] Saved to {report_path.name}")

    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " WEEK 1 ORCHESTRATION COMPLETE ".center(68) + "║")
    print("║" + f" Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ".center(68) + "║")
    print("╚" + "=" * 68 + "╝")


if __name__ == "__main__":
    orchestrate_week1()
