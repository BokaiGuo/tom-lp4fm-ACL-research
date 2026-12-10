#!/usr/bin/env python3
"""Assemble the R5 OLMo panel freeze bundle for external timestamping.

The bundle hashes every input that R5 scoring depends on: the behavioral
mainline contract and protocol, the four banks, their renderer audits, the R2
pseudoword corpus and field-label map, the OLMo tokenizer audit, the panel
manifest, each checkpoint's download record, the R3 analysis, the R4 sample,
and the scoring runner. Its own sha256 is what an external timestamp (for
example an OSF registration) must name, and the runner checks that.

This script writes ``status: prepared_not_registered``. It never sets
``scoring_authorized`` and cannot create an external registration.
``--check`` exits non-zero when any hashed file has changed since the bundle
was written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path("acl2027_workspace/r5_olmo_panel_freeze_bundle_20261122.json")
PANEL = Path("runs/acl2027_r5_olmo2_panel_draft_20261122")
BANKS = {
    "A_natural": "runs/acl2027_behavioral_mainline_banks_draft_20261122",
    "B_natural": "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122",
    "A_pseudoword": "runs/acl2027_r2_pseudoword_banks_draft_20261122",
    "B_pseudoword": "runs/acl2027_r2_pseudoword_experiment_b_draft_20261122",
}
FILES = {
    "behavioral_mainline_contract": "acl2027_workspace/behavioral_mainline_contract_20261122.json",
    "behavioral_mainline_protocol": "docs/research/acl2027_behavioral_mainline_protocol_20261122.md",
    "r2_pseudoword_corpus": "runs/acl2027_r2_pseudoword_corpus_draft_20261122/world_split_manifest.jsonl",
    "r2_field_label_map": "runs/acl2027_r2_pseudoword_corpus_draft_20261122/field_label_map.json",
    "r2_lexicon_audit": "runs/acl2027_r2_pseudoword_corpus_draft_20261122/lexicon_audit.json",
    "r3_analysis": "scripts/analyze_acl2027_r3_double_cancellation.py",
    "gate_analysis": "scripts/analyze_acl2027_behavioral_mainline_gates.py",
    "r1_wording_module": "scripts/acl2027_r1_wording.py",
    "robustness_analysis": "scripts/analyze_acl2027_robustness_r1_r2_r4.py",
    "r4_generation_runner": "scripts/run_acl2027_r4_generation_sentinel.py",
    "resumable_scoring": "scripts/acl2027_resumable_scoring.py",
    "gpu_exclusive": "scripts/acl2027_gpu_exclusive.py",
    "run_planner": "scripts/plan_acl2027_authorized_runs.py",
    "r1_wording_inventory": "acl2027_workspace/r1_wording_inventory_20261123.json",
    "r1_split_assignment": "acl2027_workspace/r1_annotation_packet_20261123/split_assignment.json",
    "bank_builder_a": "scripts/build_acl2027_behavioral_mainline_banks.py",
    "bank_builder_b": "scripts/build_acl2027_behavioral_mainline_experiment_b.py",
    "r4_sample": "runs/acl2027_r4_generation_sentinel_draft_20261122/sample.jsonl",
    "r4_manifest": "runs/acl2027_r4_generation_sentinel_draft_20261122/manifest.json",
    "r5_panel_manifest": str(PANEL / "panel_manifest.json"),
    "r5_olmo_tokenizer_audit": str(PANEL / "olmo_tokenizer_audit.json"),
    "r5_runner": "scripts/run_acl2027_r5_olmo_panel_scoring.py",
    "primary_panel_runner": "scripts/run_acl2027_behavioral_mainline_scoring.py",
    "primary_model_panel": "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json",
    "primary_scoring_function_source": "scripts/run_acl2027_fresh_joint_scoring_activations.py",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> tuple[dict, list[str]]:
    missing: list[str] = []
    files: dict[str, dict[str, str]] = {}

    def add(key: str, rel: str) -> None:
        p = REPO / rel
        if p.is_file():
            files[key] = {"path": rel, "sha256": sha256(p)}
        else:
            missing.append(rel)

    for key, rel in FILES.items():
        add(key, rel)
    bank_sha = {}
    for label, d in BANKS.items():
        name = "experiment_a_banks.jsonl" if label.startswith("A") else "experiment_b_banks.jsonl"
        add(f"bank:{label}", f"{d}/{name}")
        add(f"renderer_audit:{label}", f"{d}/renderer_audit.json")
        if f"bank:{label}" in files:
            bank_sha[label] = files[f"bank:{label}"]["sha256"]
    manifest = json.loads((REPO / PANEL / "panel_manifest.json").read_text())
    checkpoints = []
    for c in manifest["checkpoints"]:
        rec = f"{PANEL}/weights/{c['checkpoint_id']}/download_record.json"
        add(f"download_record:{c['checkpoint_id']}", rec)
        checkpoints.append({"checkpoint_id": c["checkpoint_id"], "repo_id": c["repo_id"], "commit": c["commit"],
                            "download_complete": (REPO / rec).is_file()})
    return {"files": files, "bank_sha256": bank_sha, "checkpoints": checkpoints}, missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = REPO / OUT
    if args.check:
        if not out.is_file():
            print("no bundle written yet")
            return 1
        bundle = json.loads(out.read_text())
        stale = [v["path"] for v in bundle["hashes"]["files"].values()
                 if not (REPO / v["path"]).is_file() or sha256(REPO / v["path"]) != v["sha256"]]
        print(json.dumps({"bundle_sha256": sha256(out), "stale": stale}, indent=2))
        return 1 if stale else 0
    hashes, missing = collect()
    incomplete = [c["checkpoint_id"] for c in hashes["checkpoints"] if not c["download_complete"]]
    bundle = {
        "schema_version": "acl2027_r5_olmo_panel_freeze_bundle_v1",
        "status": "prepared_not_registered",
        "scoring_authorized": False,
        "claim_eligible": False,
        "purpose": ("Single artifact whose sha256 an external timestamp must name before R5 scoring. "
                    "Preparing it authorizes nothing."),
        "hashes": hashes,
        "missing_inputs": missing,
        "checkpoints_not_yet_downloaded": incomplete,
        "ready_for_registration": not missing and not incomplete,
        "authorization_requirements": {
            "schema_version": "acl2027_r5_olmo_panel_authorization_v1",
            "status": "externally_timestamped_execution_authorized",
            "external_timestamp": "object with https uri, timestamp, verified=true, artifact_sha256=<this bundle's sha256>",
            "must_list": ["bank_sha256", "panel_manifest_sha256", "contract_sha256", "checkpoints"],
            "fixture": False,
        },
    }
    out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"bundle": str(OUT), "sha256": sha256(out), "ready_for_registration":
                      bundle["ready_for_registration"], "missing_inputs": missing,
                      "checkpoints_not_yet_downloaded": incomplete}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
