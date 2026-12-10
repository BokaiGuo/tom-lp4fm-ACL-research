#!/usr/bin/env python3
"""Validate the ACL 2027 fresh controlled corpus and split bundle."""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

try:  # Imported as scripts.validate_* under pytest.
    from scripts.build_acl2027_fresh_controlled_corpus import (
        ARTIFACT_STATUS,
        BUILD_ID,
        CANDIDATE_COMPONENTS,
        CANDIDATE_ROLES,
        FACTOR_LEVELS,
        SCHEMA_VERSION,
        SPLIT_SIZES,
        TERMINATED_TOKENIZATION_CONTRACT,
        TOKENIZATION_CONTRACT,
        TOPOLOGIES,
        canonical_json,
        component_disjointness_errors,
        digest_json,
        digest_text,
        fractional_factorial_runs,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        validate_fractional_factorial,
    )
except ModuleNotFoundError:  # Executed directly from the scripts directory.
    from build_acl2027_fresh_controlled_corpus import (
        ARTIFACT_STATUS,
        BUILD_ID,
        CANDIDATE_COMPONENTS,
        CANDIDATE_ROLES,
        FACTOR_LEVELS,
        SCHEMA_VERSION,
        SPLIT_SIZES,
        TERMINATED_TOKENIZATION_CONTRACT,
        TOKENIZATION_CONTRACT,
        TOPOLOGIES,
        canonical_json,
        component_disjointness_errors,
        digest_json,
        digest_text,
        fractional_factorial_runs,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        validate_fractional_factorial,
    )


def _check(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _pairwise_disjoint(
    errors: list[str], label: str, values: Mapping[str, set[str]]
) -> None:
    for left, right in itertools.combinations(SPLIT_SIZES, 2):
        overlap = sorted(values[left] & values[right])
        _check(errors, not overlap, f"{label} overlap {left}/{right}: {overlap[:10]}")


def validate_bundle(
    repo: Path,
    bundle_dir: Path,
    *,
    recompute_tokenization: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    decision_path = bundle_dir / "manifest_decision.json"
    corpus_path = bundle_dir / "fresh_controlled_corpus.jsonl"
    split_path = bundle_dir / "world_split_manifest.jsonl"
    banks_path = bundle_dir / "candidate_phrase_banks.json"
    notes_path = bundle_dir / "notes.txt"
    for path in (decision_path, corpus_path, split_path, banks_path, notes_path):
        if not path.is_file():
            errors.append(f"missing bundle file: {path.name}")
    if errors:
        return {"decision": "FAIL", "errors": errors, "bundle_dir": str(bundle_dir)}

    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    corpus = read_jsonl(corpus_path)
    worlds = read_jsonl(split_path)
    banks = json.loads(banks_path.read_text(encoding="utf-8"))

    _check(errors, decision.get("schema_version") == SCHEMA_VERSION, "schema version mismatch")
    _check(errors, decision.get("build_id") == BUILD_ID, "build ID mismatch")
    _check(errors, decision.get("artifact_status") == ARTIFACT_STATUS, "artifact status changed")
    _check(errors, decision.get("claim_eligible") is False, "bundle cannot be claim eligible")
    _check(errors, decision.get("scoring_authorized") is False, "bundle cannot authorize scoring")
    _check(errors, decision.get("model_execution_performed") is False, "bundle cannot report model execution")
    _check(errors, decision.get("external_preregistration") is False, "bundle cannot claim external preregistration")
    for field in ("claim_eligible", "scoring_authorized", "model_execution_performed"):
        _check(errors, banks.get(field) is False, f"phrase bank {field} must be false")

    output_specs = decision.get("outputs", {})
    for path, expected_rows in (
        (corpus_path, sum(SPLIT_SIZES.values()) * 8),
        (split_path, sum(SPLIT_SIZES.values())),
    ):
        spec = output_specs.get(path.name, {})
        _check(errors, spec.get("sha256") == sha256(path), f"{path.name}: SHA-256 mismatch")
        _check(errors, spec.get("rows") == expected_rows, f"{path.name}: declared row count mismatch")
    _check(errors, output_specs.get(banks_path.name, {}).get("sha256") == sha256(banks_path), "candidate_phrase_banks.json: SHA-256 mismatch")
    _check(errors, output_specs.get(notes_path.name, {}).get("sha256") == sha256(notes_path), "notes.txt: SHA-256 mismatch")
    _check(errors, len(corpus) == sum(SPLIT_SIZES.values()) * 8, "corpus must contain 2880 rows")
    _check(errors, len(worlds) == sum(SPLIT_SIZES.values()), "split manifest must contain 360 worlds")

    source_contracts = decision.get("source_contracts", {})
    panel_spec = source_contracts.get("frozen_model_panel", {})
    power_spec = source_contracts.get("gate_c_power_plan", {})
    panel_path = repo / str(panel_spec.get("path", ""))
    power_path = repo / str(power_spec.get("path", ""))
    _check(errors, panel_path.is_file(), "frozen model panel path missing")
    _check(errors, power_path.is_file(), "power plan path missing")
    if panel_path.is_file():
        _check(errors, panel_spec.get("sha256") == sha256(panel_path), "frozen model panel hash mismatch")
    if power_path.is_file():
        _check(errors, power_spec.get("sha256") == sha256(power_path), "power plan hash mismatch")
        power = json.loads(power_path.read_text(encoding="utf-8"))
        selected = power.get("selected_split_sizes", {})
        _check(errors, selected.get("discovery_worlds") == 120, "power plan discovery size changed")
        _check(errors, selected.get("validation_worlds") == 60, "power plan validation size changed")
        _check(errors, selected.get("locked_test_worlds") == 180, "power plan locked-test size changed")
        _check(errors, power.get("scoring_authorized") is False, "power plan authorizes scoring")

    world_ids = [str(world.get("world_id")) for world in worlds]
    cell_ids = [str(row.get("cell_id")) for row in corpus]
    _check(errors, len(world_ids) == len(set(world_ids)), "world IDs are not unique")
    _check(errors, len(cell_ids) == len(set(cell_ids)), "cell IDs are not unique")
    world_by_id = {str(world["world_id"]): world for world in worlds if "world_id" in world}
    corpus_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in corpus:
        corpus_by_world[str(row.get("world_id"))].append(row)
    _check(errors, set(corpus_by_world) == set(world_by_id), "corpus/split world inventory mismatch")

    worlds_by_split = {
        split: [world for world in worlds if world.get("split") == split]
        for split in SPLIT_SIZES
    }
    for split, expected in SPLIT_SIZES.items():
        _check(errors, len(worlds_by_split[split]) == expected, f"{split}: expected {expected} worlds")
        topology_counts = Counter(str(world.get("topology")) for world in worlds_by_split[split])
        _check(
            errors,
            topology_counts == Counter({topology: expected // 4 for topology in TOPOLOGIES}),
            f"{split}: topology is not exactly balanced: {dict(topology_counts)}",
        )

    split_worlds = {split: {str(w["world_id"]) for w in rows} for split, rows in worlds_by_split.items()}
    split_templates = {split: {str(w["template_family"]) for w in rows} for split, rows in worlds_by_split.items()}
    split_lexicons = {split: {str(w["lexicon_bank_id"]) for w in rows} for split, rows in worlds_by_split.items()}
    _pairwise_disjoint(errors, "world", split_worlds)
    _pairwise_disjoint(errors, "template family", split_templates)
    _pairwise_disjoint(errors, "lexicon bank", split_lexicons)
    for split in SPLIT_SIZES:
        _check(errors, len(split_templates[split]) == 4, f"{split}: expected four template families")
        _check(errors, len(split_lexicons[split]) == 1, f"{split}: expected one frozen lexicon bank")

    for message in component_disjointness_errors():
        errors.append(message)
    phrase_sets: dict[str, set[str]] = {}
    adjective_sets: dict[str, set[str]] = {}
    noun_sets: dict[str, set[str]] = {}
    for split, expected_worlds in SPLIT_SIZES.items():
        bank = banks.get("banks", {}).get(split, {})
        groups = bank.get("selected_quadruples", [])
        _check(errors, len(groups) == expected_worlds, f"{split}: phrase bank group count mismatch")
        phrases = [str(phrase) for group in groups for phrase in group]
        phrase_sets[split] = set(phrases)
        _check(errors, len(phrases) == expected_worlds * 4, f"{split}: wrong selected phrase count")
        _check(errors, len(phrases) == len(set(phrases)), f"{split}: phrase reuse within split")
        components = bank.get("component_vocabulary", {})
        adjective_sets[split] = set(map(str, components.get("adjectives", [])))
        noun_sets[split] = set(map(str, components.get("nouns", [])))
        _check(errors, adjective_sets[split] == set(CANDIDATE_COMPONENTS[split]["adjectives"]), f"{split}: adjective bank changed")
        _check(errors, noun_sets[split] == set(CANDIDATE_COMPONENTS[split]["nouns"]), f"{split}: noun bank changed")
    _pairwise_disjoint(errors, "candidate phrase", phrase_sets)
    _pairwise_disjoint(errors, "candidate adjective", adjective_sets)
    _pairwise_disjoint(errors, "candidate noun", noun_sets)

    expected_runs = fractional_factorial_runs()
    for message in validate_fractional_factorial(expected_runs):
        errors.append(message)
    expected_by_run = {run["run"]: run for run in expected_runs}
    model_ids = decision.get("tokenization_contract", {}).get("tokenizer_analysis_ids", [])
    _check(errors, len(model_ids) == 4 and len(set(model_ids)) == 4, "decision must name four tokenizers")

    for world_id, world_rows in corpus_by_world.items():
        world = world_by_id.get(world_id)
        if world is None:
            continue
        prefix = f"{world_id}:"
        _check(errors, len(world_rows) == 8, f"{prefix} expected 8 fractional cells")
        _check(errors, {row.get("fractional_run") for row in world_rows} == set(range(1, 9)), f"{prefix} run IDs incomplete")
        identities = {canonical_json(row.get("candidate_answers")) for row in world_rows}
        _check(errors, len(identities) == 1, f"{prefix} candidate identities changed across cells")
        expected_candidates = world.get("candidate_answers", {})
        _check(errors, identities == {canonical_json(expected_candidates)}, f"{prefix} corpus/split candidates disagree")
        _check(errors, world.get("candidate_identity_sha256") == digest_json(expected_candidates), f"{prefix} split candidate hash mismatch")
        for row in world_rows:
            cell = str(row.get("cell_id", prefix))
            run = expected_by_run.get(row.get("fractional_run"))
            _check(errors, run is not None and row.get("factors") == run["factors"], f"{cell}: fractional factors changed")
            _check(errors, row.get("schema_version") == SCHEMA_VERSION, f"{cell}: schema mismatch")
            _check(errors, row.get("build_id") == BUILD_ID, f"{cell}: build mismatch")
            _check(errors, row.get("artifact_status") == ARTIFACT_STATUS, f"{cell}: status mismatch")
            _check(errors, row.get("claim_eligible") is False, f"{cell}: claim eligible")
            _check(errors, row.get("scoring_authorized") is False, f"{cell}: scoring authorized")
            _check(errors, row.get("model_execution_performed") is False, f"{cell}: reports model execution")
            _check(errors, row.get("external_preregistration") is False, f"{cell}: claims external preregistration")
            _check(errors, row.get("split") == world.get("split"), f"{cell}: split mismatch")
            _check(errors, row.get("template_family") == world.get("template_family"), f"{cell}: template mismatch")
            _check(errors, row.get("lexicon_bank_id") == world.get("lexicon_bank_id"), f"{cell}: lexicon mismatch")
            _check(errors, row.get("topology") == world.get("topology"), f"{cell}: topology mismatch")
            candidates = row.get("candidate_answers", {})
            _check(errors, set(candidates) == set(CANDIDATE_ROLES), f"{cell}: candidate roles changed")
            _check(errors, len(set(candidates.values())) == 4, f"{cell}: candidate strings collide")
            _check(errors, row.get("candidate_identity_sha256") == digest_json(candidates), f"{cell}: candidate hash mismatch")
            _check(errors, row.get("correct_candidate_role") == "queried_belief", f"{cell}: correct role changed")
            _check(errors, row.get("correct_candidate_string") == candidates.get("queried_belief"), f"{cell}: correct string mismatch")
            prompt = str(row.get("prompt", ""))
            _check(errors, prompt.endswith("Answer:"), f"{cell}: query is not last")
            _check(errors, row.get("prompt_sha256") == digest_text(prompt), f"{cell}: prompt hash mismatch")
            for candidate in candidates.values():
                _check(errors, str(candidate) in prompt, f"{cell}: candidate absent from prompt: {candidate!r}")
            _check(errors, row.get("tokenization_contract") == TOKENIZATION_CONTRACT, f"{cell}: primary tokenization contract changed")
            _check(errors, row.get("terminated_tokenization_contract") == TERMINATED_TOKENIZATION_CONTRACT, f"{cell}: terminated tokenization contract changed")
            stored = row.get("tokenization_by_model", {})
            _check(errors, set(stored) == set(model_ids), f"{cell}: tokenizer metadata inventory mismatch")
            for analysis_id, metadata in stored.items():
                counts = metadata.get("candidate_role_token_counts", {})
                newline_counts = metadata.get("candidate_role_plus_newline_token_counts", {})
                _check(errors, set(counts) == set(CANDIDATE_ROLES), f"{cell}/{analysis_id}: role counts missing")
                _check(errors, len(set(counts.values())) == 1, f"{cell}/{analysis_id}: unequal candidate counts")
                _check(errors, len(set(newline_counts.values())) == 1, f"{cell}/{analysis_id}: unequal terminated counts")
                _check(errors, metadata.get("prompt_prefix_stable") is True, f"{cell}/{analysis_id}: unstable prompt prefix")

    tokenizers: dict[str, Any] = {}
    if recompute_tokenization and panel_path.is_file():
        panel = json.loads(panel_path.read_text(encoding="utf-8"))
        try:
            tokenizers = load_panel_tokenizers(repo, panel)
        except Exception as exc:  # fail closed and report exact loading failure
            errors.append(f"cannot load frozen tokenizers: {exc}")
        if tokenizers:
            for row in corpus:
                cell = str(row["cell_id"])
                prompt = str(row["prompt"])
                candidates = row["candidate_answers"]
                for analysis_id, tokenizer in tokenizers.items():
                    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
                    counts = {
                        role: len(joint_suffix_ids(tokenizer, prompt, candidates[role], newline=False))
                        for role in CANDIDATE_ROLES
                    }
                    newline_counts = {
                        role: len(joint_suffix_ids(tokenizer, prompt, candidates[role], newline=True))
                        for role in CANDIDATE_ROLES
                    }
                    stored = row["tokenization_by_model"].get(analysis_id, {})
                    _check(errors, stored.get("prompt_token_count") == len(prompt_ids), f"{cell}/{analysis_id}: prompt token count mismatch")
                    _check(errors, stored.get("candidate_role_token_counts") == counts, f"{cell}/{analysis_id}: joint token counts mismatch")
                    _check(errors, stored.get("candidate_role_plus_newline_token_counts") == newline_counts, f"{cell}/{analysis_id}: terminated token counts mismatch")
                    _check(errors, len(set(counts.values())) == 1, f"{cell}/{analysis_id}: recomputed joint lengths unequal")
                    _check(errors, len(set(newline_counts.values())) == 1, f"{cell}/{analysis_id}: recomputed terminated lengths unequal")

    summary = {
        "decision": "PASS" if not errors else "FAIL",
        "bundle_dir": str(bundle_dir),
        "errors": errors,
        "counts": {
            "worlds": len(worlds),
            "rows": len(corpus),
            "splits": {split: len(rows) for split, rows in worlds_by_split.items()},
            "tokenizers_recomputed": len(tokenizers),
        },
        "checks": {
            "world_template_lexicon_disjoint": not any("overlap" in error for error in errors),
            "topology_balanced": not any("topology is not" in error for error in errors),
            "fractional_factorial_balanced": not any("fractional" in error for error in errors),
            "candidate_identity_fixed": not any("candidate identities changed" in error for error in errors),
            "joint_boundary_equal_all_four_tokenizers": not any("token count" in error or "lengths unequal" in error or "retokenizes" in error for error in errors),
            "scoring_authorized": False,
            "model_execution_performed": False,
            "external_preregistration": False,
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("runs/acl2027_fresh_controlled_corpus_draft_20261120"),
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--skip-tokenizer-recompute", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    bundle = args.bundle_dir if args.bundle_dir.is_absolute() else repo / args.bundle_dir
    report = args.report
    if report is None:
        report = bundle / "manifest_validation.json"
    elif not report.is_absolute():
        report = repo / report
    result = validate_bundle(
        repo,
        bundle,
        recompute_tokenization=not args.skip_tokenizer_recompute,
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if result["decision"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
