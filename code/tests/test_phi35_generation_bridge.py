from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/coling2027_phi35_generation_bridge_20261009"
RESULT = ROOT / "results/coling2027/phi35_generation_bridge_20261009"
MANIFEST_SHA = "1e5d366222a7893fbf131f194f10e1f46dc532eef7479312e048a97108606b0a"
SCORES_SHA = "8f28d6d4f2bb584fdd3a87817b4c19044af6f0ab28feeb65dd24046b9ee5959f"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phi_manifest_is_frozen_and_exact() -> None:
    manifest = RUN / "manifest.jsonl"
    decision = json.loads((RESULT / "manifest_decision.json").read_text())
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    assert sha256(manifest) == MANIFEST_SHA
    assert decision["decision"] == "multitoken_manifest_ready"
    assert decision["candidate_tokens"] == 3
    assert decision["n_rows"] == 720
    assert len(rows) == len({row["stimulus_id"] for row in rows}) == 720
    assert len({row["crossed_item_id"] for row in rows}) == 20
    assert {row["context_actual_tokens"] for row in rows} == {1024, 2048}
    assert all(row["context_length_hit"] for row in rows)


def test_phi_scores_and_generations_match_frozen_sources() -> None:
    scores_path = RUN / "phi35_complete_sequence_scores.csv"
    generations_path = RUN / "phi35_greedy_generations.csv"
    scores = read_csv(scores_path)
    generations = read_csv(generations_path)
    assert sha256(scores_path) == SCORES_SHA
    assert len(scores) == len({row["stimulus_id"] for row in scores}) == 720
    assert all(row["scoring_dtype"] == "bfloat16" for row in scores)
    assert all(row["scoring_manifest_sha256"] == MANIFEST_SHA for row in scores)
    assert all(
        math.isfinite(float(row[field]))
        for row in scores
        for field in (
            "belief_logprob",
            "reality_logprob",
            "other_agent_logprob",
            "object_distractor_logprob",
        )
    )
    assert all(
        len(pieces) == 3
        for row in scores
        for pieces in json.loads(row["candidate_token_logprobs_json"]).values()
    )
    assert len(generations) == len({row["stimulus_id"] for row in generations}) == 720
    assert all(row["generation_mapping_status"] == "mapped_unique" for row in generations)
    assert all(row["generation_dtype"] == "bfloat16" for row in generations)
    assert all(row["generation_source_sha256"] == SCORES_SHA for row in generations)


def test_four_model_verdict_preserves_model_conditional_boundary() -> None:
    report = json.loads((RESULT / "four_architecture_decision.json").read_text())
    by_model = {entry["model"]: entry for entry in report["models"]}
    assert report["four_architecture_complete"] is True
    assert report["four_architecture_gate_pass"] is False
    assert report["decision"] == "typed_output_hidden_capture_partial_or_model_conditional"
    assert by_model["Phi-3.5-mini-instruct"]["output_bridge_gate_pass"] is True
    assert by_model["Llama-3.2-3B-Instruct"]["output_bridge_gate_pass"] is False
    phi = by_model["Phi-3.5-mini-instruct"]["metrics"]
    assert math.isclose(phi["mapping_rate"]["estimate"], 1.0)
    assert math.isclose(phi["generated_wrong_given_binary"]["estimate"], 95 / 578)
    assert phi["generated_wrong_given_binary"]["ci_low"] > 0.05
    assert phi["generated_wrong_given_high_margin_binary"]["ci_low"] > 0.05
    assert phi["audit_generation_risk_difference"]["ci_low"] < 0
    assert phi["audit_generation_risk_difference"]["ci_high"] > 0
