#!/usr/bin/env python3
"""Fail-closed validation for the tokenizer-only dual-interface corpus."""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

try:
    from scripts import build_acl2027_dual_interface_balanced_corpus as build
    from scripts import build_acl2027_fresh_controlled_corpus as primary
except ModuleNotFoundError:  # direct execution from scripts/
    import build_acl2027_dual_interface_balanced_corpus as build
    import build_acl2027_fresh_controlled_corpus as primary


def _check(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _repo_path(repo: Path, value: Any, errors: list[str], label: str) -> Path:
    path = (repo / str(value)).resolve()
    if not path.is_relative_to(repo):
        errors.append(f"{label}: source path escapes repository")
    return path


def _pairwise_disjoint(
    errors: list[str], label: str, values: Mapping[str, set[str]]
) -> None:
    for left, right in itertools.combinations(primary.SPLIT_SIZES, 2):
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
    corpus_path = bundle_dir / "dual_interface_balanced_corpus.jsonl"
    split_path = bundle_dir / "world_split_manifest.jsonl"
    banks_path = bundle_dir / "candidate_phrase_banks.json"
    notes_path = bundle_dir / "notes.txt"
    for path in (decision_path, corpus_path, split_path, banks_path, notes_path):
        if not path.is_file():
            errors.append(f"missing bundle file: {path.name}")
    if errors:
        return {"decision": "FAIL", "bundle_dir": str(bundle_dir), "errors": errors}

    try:
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        rows = build.read_jsonl(corpus_path)
        worlds = build.read_jsonl(split_path)
        banks = json.loads(banks_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "decision": "FAIL",
            "bundle_dir": str(bundle_dir),
            "errors": [f"cannot parse bundle: {exc}"],
        }

    _check(errors, decision.get("schema_version") == build.SCHEMA_VERSION, "schema mismatch")
    _check(errors, decision.get("build_id") == build.BUILD_ID, "build ID mismatch")
    _check(
        errors,
        decision.get("artifact_status") == build.ARTIFACT_STATUS,
        "artifact status mismatch",
    )
    forbidden_true = (
        "claim_eligible",
        "scoring_authorized",
        "model_weights_loaded",
        "model_execution_performed",
        "training_performed",
        "parameter_updates_performed",
        "selection_uses_model_outputs",
        "external_preregistration",
    )
    for field in forbidden_true:
        _check(errors, decision.get(field) is False, f"decision {field} must be false")
        _check(errors, banks.get(field) is False, f"phrase bank {field} must be false")

    output_specs = decision.get("outputs", {})
    for path, expected_rows in ((corpus_path, 2880), (split_path, 360)):
        spec = output_specs.get(path.name, {})
        _check(errors, spec.get("sha256") == build.sha256(path), f"{path.name}: SHA-256 mismatch")
        _check(errors, spec.get("rows") == expected_rows, f"{path.name}: row declaration mismatch")
    for path in (banks_path, notes_path):
        _check(
            errors,
            output_specs.get(path.name, {}).get("sha256") == build.sha256(path),
            f"{path.name}: SHA-256 mismatch",
        )
    _check(errors, len(rows) == 2880, "corpus must contain exactly 2,880 rows")
    _check(errors, len(worlds) == 360, "split manifest must contain exactly 360 worlds")

    source_contracts = decision.get("source_contracts", {})
    expected_sources = {
        "builder_script",
        "base_corpus_builder_script",
        "feasibility_auditor_script",
        "frozen_model_panel",
        "gate_c_power_plan",
        "source_manifest_decision",
        "source_fresh_controlled_corpus",
        "source_world_split_manifest",
        "source_candidate_phrase_banks",
        "source_notes",
        "dual_interface_feasibility_audit",
    }
    _check(errors, set(source_contracts) == expected_sources, "source contract inventory changed")
    source_paths: dict[str, Path] = {}
    for label in sorted(expected_sources):
        record = source_contracts.get(label, {})
        path = _repo_path(repo, record.get("path", ""), errors, label)
        source_paths[label] = path
        _check(errors, path.is_file(), f"{label}: source file missing")
        if path.is_file():
            _check(
                errors,
                record.get("sha256") == build.sha256(path),
                f"{label}: source SHA-256 mismatch",
            )

    source_rows: list[dict[str, Any]] = []
    source_worlds: list[dict[str, Any]] = []
    feasibility: dict[str, Any] = {}
    panel: dict[str, Any] = {}
    if source_paths.get("source_fresh_controlled_corpus", Path()).is_file():
        source_rows = build.read_jsonl(source_paths["source_fresh_controlled_corpus"])
    if source_paths.get("source_world_split_manifest", Path()).is_file():
        source_worlds = build.read_jsonl(source_paths["source_world_split_manifest"])
    if source_paths.get("dual_interface_feasibility_audit", Path()).is_file():
        feasibility = json.loads(
            source_paths["dual_interface_feasibility_audit"].read_text(encoding="utf-8")
        )
    if source_paths.get("frozen_model_panel", Path()).is_file():
        panel = json.loads(source_paths["frozen_model_panel"].read_text(encoding="utf-8"))
    _check(errors, len(source_rows) == 2880, "source corpus cardinality changed")
    _check(errors, len(source_worlds) == 360, "source world cardinality changed")

    dimensions = decision.get("tokenization_contract", {}).get("signature_dimensions")
    _check(
        errors,
        dimensions == list(build.INTERFACE_SIGNATURE_DIMENSIONS),
        "16-dimensional interface signature order changed",
    )
    _check(
        errors,
        banks.get("signature_dimensions") == list(build.INTERFACE_SIGNATURE_DIMENSIONS),
        "phrase-bank interface signature order changed",
    )
    _check(
        errors,
        decision.get("tokenization_contract", {}).get("signature_dimension_count") == 16,
        "signature dimension count is not 16",
    )
    _check(
        errors,
        decision.get("tokenization_contract", {}).get("tokenizer_analysis_ids")
        == list(build.EXPECTED_TOKENIZER_IDS),
        "frozen four-tokenizer inventory changed",
    )

    world_ids = [str(world.get("world_id")) for world in worlds]
    cell_ids = [str(row.get("cell_id")) for row in rows]
    _check(errors, len(world_ids) == len(set(world_ids)), "world IDs are not unique")
    _check(errors, len(cell_ids) == len(set(cell_ids)), "cell IDs are not unique")
    world_by_id = {str(world["world_id"]): world for world in worlds if "world_id" in world}
    source_world_by_id = {
        str(world["world_id"]): world for world in source_worlds if "world_id" in world
    }
    source_row_by_cell = {
        str(row["cell_id"]): row for row in source_rows if "cell_id" in row
    }
    rows_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_world[str(row.get("world_id"))].append(row)
    _check(errors, set(rows_by_world) == set(world_by_id), "row/world inventory mismatch")
    _check(
        errors,
        set(world_by_id) == set(source_world_by_id),
        "source world IDs or split membership changed",
    )

    worlds_by_split = {
        split: [world for world in worlds if world.get("split") == split]
        for split in primary.SPLIT_SIZES
    }
    for split, expected in primary.SPLIT_SIZES.items():
        _check(errors, len(worlds_by_split[split]) == expected, f"{split}: wrong world count")
        topologies = Counter(str(world.get("topology")) for world in worlds_by_split[split])
        _check(
            errors,
            topologies == Counter({topology: expected // 4 for topology in primary.TOPOLOGIES}),
            f"{split}: topology balance changed: {dict(topologies)}",
        )
    _pairwise_disjoint(
        errors,
        "world",
        {split: {str(w["world_id"]) for w in values} for split, values in worlds_by_split.items()},
    )
    _pairwise_disjoint(
        errors,
        "template family",
        {
            split: {str(w["template_family"]) for w in values}
            for split, values in worlds_by_split.items()
        },
    )
    _pairwise_disjoint(
        errors,
        "lexicon bank",
        {
            split: {str(w["lexicon_bank_id"]) for w in values}
            for split, values in worlds_by_split.items()
        },
    )

    selected_groups: dict[str, list[tuple[str, ...]]] = {}
    selected_signatures: dict[str, dict[tuple[str, ...], tuple[int, ...]]] = {}
    phrase_sets: dict[str, set[str]] = {}
    for split, count in primary.SPLIT_SIZES.items():
        bank = banks.get("banks", {}).get(split, {})
        records = bank.get("selected_quadruple_records", [])
        groups = [tuple(str(value) for value in record.get("phrases", [])) for record in records]
        signatures = {
            group: tuple(int(value) for value in record.get("signature", []))
            for group, record in zip(groups, records, strict=False)
        }
        selected_groups[split] = groups
        selected_signatures[split] = signatures
        _check(errors, len(groups) == count, f"{split}: selected group count mismatch")
        _check(
            errors,
            bank.get("selected_quadruples") == [list(group) for group in groups],
            f"{split}: selected group views disagree",
        )
        phrases = [phrase for group in groups for phrase in group]
        phrase_sets[split] = set(phrases)
        _check(errors, all(len(group) == 4 for group in groups), f"{split}: malformed quadruple")
        _check(errors, len(phrases) == 4 * count, f"{split}: phrase count mismatch")
        _check(errors, len(phrases) == len(set(phrases)), f"{split}: phrase reuse")
        curated = set(build.dual.curated_phrases(split))
        _check(errors, set(phrases) <= curated, f"{split}: phrase outside curated pool")
        _check(
            errors,
            build.canonical_json(bank.get("component_vocabulary"))
            == build.canonical_json(primary.CANDIDATE_COMPONENTS[split]),
            f"{split}: curated component vocabulary changed",
        )
        if feasibility:
            try:
                source_targets = [
                    {
                        "world_id": str(world["world_id"]),
                        "correct_candidate_string": str(
                            world["correct_candidate_string"]
                        ),
                    }
                    for world in sorted(
                        (
                            world
                            for world in source_worlds
                            if world.get("split") == split
                        ),
                        key=lambda world: int(world["split_index"]),
                    )
                ]
                expected_groups, expected_map, expected_audit = (
                    build.allocate_max_correct_string_preserving_quadruples(
                        split, feasibility, source_targets
                    )
                )
                _check(errors, groups == expected_groups, f"{split}: deterministic selection changed")
                _check(errors, signatures == expected_map, f"{split}: signature assignment changed")
                _check(
                    errors,
                    bank.get("audit") == expected_audit,
                    f"{split}: allocation audit changed",
                )
            except Exception as exc:
                errors.append(f"{split}: cannot recompute deterministic selection: {exc}")
    _pairwise_disjoint(errors, "candidate phrase", phrase_sets)

    semantic_fields = (
        "world_id",
        "split",
        "split_index",
        "template_family",
        "topology",
        "queried_agent",
        "other_agent",
        "moving_agent",
        "target_object",
        "irrelevant_object",
        "factorial_cells",
    )
    changed_correct = Counter()
    for world_id, world in world_by_id.items():
        source = source_world_by_id.get(world_id)
        if source is None:
            continue
        for field in semantic_fields:
            _check(errors, world.get(field) == source.get(field), f"{world_id}: source {field} changed")
        split = str(world.get("split"))
        split_index = int(world.get("split_index", -1))
        if split not in selected_groups or not 0 <= split_index < len(selected_groups[split]):
            errors.append(f"{world_id}: invalid split index")
            continue
        group = selected_groups[split][split_index]
        signature = selected_signatures[split].get(group, ())
        expected_candidates = build.rotate_candidates(world_id, group)  # type: ignore[arg-type]
        _check(errors, world.get("candidate_answers") == expected_candidates, f"{world_id}: candidates changed")
        _check(
            errors,
            world.get("candidate_identity_sha256") == build.digest_json(expected_candidates),
            f"{world_id}: candidate hash mismatch",
        )
        _check(errors, world.get("candidate_interface_signature") == list(signature), f"{world_id}: signature mismatch")
        _check(errors, len(signature) == 16, f"{world_id}: signature width is not 16")
        _check(errors, world.get("correct_candidate_role") == "queried_belief", f"{world_id}: correct role changed")
        _check(
            errors,
            world.get("correct_candidate_string") == expected_candidates.get("queried_belief"),
            f"{world_id}: correct string/role mismatch",
        )
        changed_correct[split] += int(
            world.get("correct_candidate_string") != source.get("correct_candidate_string")
        )

    expected_runs = {run["run"]: run for run in primary.fractional_factorial_runs()}
    for world_id, world_rows in rows_by_world.items():
        world = world_by_id.get(world_id)
        if world is None:
            continue
        _check(errors, len(world_rows) == 8, f"{world_id}: expected eight L8 rows")
        _check(
            errors,
            {row.get("fractional_run") for row in world_rows} == set(range(1, 9)),
            f"{world_id}: fractional run inventory changed",
        )
        identities = {build.canonical_json(row.get("candidate_answers")) for row in world_rows}
        _check(errors, identities == {build.canonical_json(world.get("candidate_answers"))}, f"{world_id}: candidates vary within world")
        for row in world_rows:
            cell = str(row.get("cell_id"))
            source_row = source_row_by_cell.get(cell)
            run = expected_runs.get(row.get("fractional_run"))
            _check(errors, run is not None, f"{cell}: invalid fractional run")
            if run is not None:
                _check(errors, row.get("factors") == run["factors"], f"{cell}: factors changed")
            for field in forbidden_true:
                _check(errors, row.get(field) is False, f"{cell}: {field} must be false")
            _check(errors, row.get("schema_version") == build.SCHEMA_VERSION, f"{cell}: schema mismatch")
            _check(errors, row.get("build_id") == build.BUILD_ID, f"{cell}: build mismatch")
            _check(errors, row.get("template_family") == world.get("template_family"), f"{cell}: template mismatch")
            _check(errors, row.get("topology") == world.get("topology"), f"{cell}: topology mismatch")
            _check(errors, row.get("candidate_answers") == world.get("candidate_answers"), f"{cell}: candidates mismatch")
            _check(errors, row.get("correct_candidate_role") == "queried_belief", f"{cell}: correct role changed")
            prompt = str(row.get("prompt", ""))
            _check(errors, row.get("prompt_sha256") == build.digest_text(prompt), f"{cell}: prompt hash mismatch")
            try:
                query = build.final_query(prompt)
                _check(errors, row.get("final_query") == query, f"{cell}: stored final query mismatch")
                _check(errors, row.get("final_query_sha256") == build.digest_text(query), f"{cell}: query hash mismatch")
                if source_row is not None:
                    _check(errors, query == build.final_query(str(source_row["prompt"])), f"{cell}: source final query changed")
            except Exception as exc:
                errors.append(f"{cell}: invalid final query boundary: {exc}")
            if run is not None:
                expected_prompt = primary.render_prompt(world, run["factors"])
                _check(errors, prompt == expected_prompt, f"{cell}: prompt is not a deterministic rendering")
            signature = row.get("candidate_interface_signature")
            _check(errors, signature == world.get("candidate_interface_signature"), f"{cell}: row/world signature mismatch")
            _check(errors, row.get("candidate_interface_signature_sha256") == build.digest_json(signature), f"{cell}: signature hash mismatch")
            _check(errors, row.get("interface_signature_dimensions") == list(build.INTERFACE_SIGNATURE_DIMENSIONS), f"{cell}: dimension order mismatch")
            metadata = row.get("tokenization_by_model", {})
            _check(errors, set(metadata) == set(build.EXPECTED_TOKENIZER_IDS), f"{cell}: tokenizer metadata inventory mismatch")
            for analysis_id, model_record in metadata.items():
                interfaces = model_record.get("interfaces", {})
                _check(errors, set(interfaces) == set(build.dual.INTERFACES), f"{cell}/{analysis_id}: interface inventory mismatch")
                for interface, interface_record in interfaces.items():
                    terminations = interface_record.get("terminations", {})
                    _check(errors, set(terminations) == set(build.dual.TERMINATIONS), f"{cell}/{analysis_id}/{interface}: termination inventory mismatch")
                    for termination, term_record in terminations.items():
                        counts = term_record.get("candidate_role_token_counts", {})
                        _check(errors, set(counts) == set(primary.CANDIDATE_ROLES), f"{cell}/{analysis_id}/{interface}/{termination}: candidate roles missing")
                        _check(errors, len(set(counts.values())) == 1, f"{cell}/{analysis_id}/{interface}/{termination}: unequal candidate lengths")
                        _check(errors, term_record.get("all_four_candidates_equal_length") is True, f"{cell}/{analysis_id}/{interface}/{termination}: equality flag false")
                        _check(errors, term_record.get("all_four_candidate_boundaries_valid") is True, f"{cell}/{analysis_id}/{interface}/{termination}: boundary flag false")

    preservation = decision.get("source_design_preservation", {})
    for field in (
        "world_ids_preserved",
        "split_membership_preserved",
        "template_families_preserved",
        "topologies_preserved",
        "actor_and_object_identities_preserved",
        "fractional_factorial_and_factors_preserved",
        "final_queries_preserved",
        "correct_candidate_role_preserved",
        "candidate_lexical_strings_regrouped",
    ):
        _check(errors, preservation.get(field) is True, f"preservation declaration {field} changed")
    _check(
        errors,
        preservation.get("worlds_with_changed_correct_candidate_string")
        == dict(sorted(changed_correct.items())),
        "changed correct-string audit mismatch",
    )
    exact_preserved = 360 - sum(changed_correct.values())
    _check(
        errors,
        preservation.get("semantic_answer_preserved_worlds") == 360,
        "semantic answer preservation must be 360/360",
    )
    _check(
        errors,
        preservation.get("semantic_answer_preserved_rate") == 1.0,
        "semantic answer preservation rate changed",
    )
    _check(
        errors,
        preservation.get("exact_correct_string_preserved_worlds") == exact_preserved,
        "exact correct-string preservation count mismatch",
    )
    _check(
        errors,
        preservation.get("exact_correct_string_preserved_rate")
        == exact_preserved / 360,
        "exact correct-string preservation rate mismatch",
    )
    certificate_upper_bound = sum(
        int(decision.get("capacity", {}).get(split, {}).get("exact_correct_string_upper_bound", -10_000))
        for split in primary.SPLIT_SIZES
    )
    _check(
        errors,
        preservation.get("exact_correct_string_preservation_upper_bound")
        == certificate_upper_bound,
        "global exact correct-string upper bound mismatch",
    )
    _check(
        errors,
        exact_preserved == certificate_upper_bound,
        "exact correct-string preservation did not achieve the certified upper bound",
    )
    _check(
        errors,
        preservation.get("exact_correct_string_preservation_upper_bound_achieved") is True,
        "upper-bound-achieved declaration changed",
    )
    expected_unavoidable = {
        split: int(
            decision.get("capacity", {})
            .get(split, {})
            .get("unavoidable_exact_correct_string_changes", -1)
        )
        for split in primary.SPLIT_SIZES
    }
    _check(
        errors,
        preservation.get("unavoidable_exact_correct_string_changes")
        == expected_unavoidable,
        "unavoidable exact-string change summary mismatch",
    )
    _check(
        errors,
        dict(sorted(changed_correct.items())) == expected_unavoidable,
        "observed exact-string changes do not match the per-split capacity certificate",
    )

    tokenizers: dict[str, Any] = {}
    if recompute_tokenization and panel:
        try:
            tokenizers = primary.load_panel_tokenizers(repo, panel)
        except Exception as exc:
            errors.append(f"cannot load frozen tokenizers: {exc}")
        if tokenizers:
            _check(
                errors,
                tuple(sorted(tokenizers)) == build.EXPECTED_TOKENIZER_IDS,
                "recomputed tokenizer identities changed",
            )
            for row in rows:
                cell = str(row.get("cell_id"))
                try:
                    recomputed, signature = build.row_interface_metadata(
                        tokenizers,
                        str(row["prompt"]),
                        row["candidate_answers"],
                        expected_signature=row["candidate_interface_signature"],
                    )
                    stored_metadata = row.get("tokenization_by_model", {})
                    # The primary scorer requires a small compatibility view
                    # (prompt_prefix_stable and newline token counts) in each
                    # model record.  Recompute validation compares the
                    # authoritative nested interface inventory only.
                    stored_interfaces = {
                        analysis_id: record.get("interfaces", {})
                        for analysis_id, record in stored_metadata.items()
                    }
                    recomputed_interfaces = {
                        analysis_id: record.get("interfaces", {})
                        for analysis_id, record in recomputed.items()
                    }
                    _check(
                        errors,
                        recomputed_interfaces == stored_interfaces,
                        f"{cell}: recomputed interface metadata mismatch",
                    )
                    _check(errors, signature == row.get("candidate_interface_signature"), f"{cell}: recomputed signature mismatch")
                except Exception as exc:
                    errors.append(f"{cell}: tokenizer recomputation failed: {exc}")

    checks = {
        "source_world_semantics_preserved": not any("source " in error and "changed" in error for error in errors),
        "final_queries_preserved": not any("final query changed" in error for error in errors),
        "candidate_phrase_pools_curated_and_disjoint": not any("phrase" in error and ("outside" in error or "overlap" in error or "reuse" in error) for error in errors),
        "all_2880_rows_have_16_equal_valid_dimensions": not any("candidate lengths" in error or "tokenizer recomputation failed" in error or "signature width" in error for error in errors),
        "selection_uses_model_outputs": False,
        "model_weights_loaded": False,
        "model_execution_performed": False,
        "training_performed": False,
        "parameter_updates_performed": False,
        "scoring_authorized": False,
    }
    return {
        "decision": "PASS" if not errors else "FAIL",
        "bundle_dir": str(bundle_dir),
        "errors": errors,
        "counts": {
            "worlds": len(worlds),
            "rows": len(rows),
            "splits": {split: len(values) for split, values in worlds_by_split.items()},
            "signature_dimensions": len(build.INTERFACE_SIGNATURE_DIMENSIONS),
            "tokenizers_recomputed": len(tokenizers),
            "interface_arms_per_tokenizer": 4,
        },
        "capacity": {
            split: {
                "available_quadruples": decision.get("capacity", {}).get(split, {}).get("available_quadruples"),
                "selected_quadruples": decision.get("capacity", {}).get(split, {}).get("selected_quadruples"),
                "unused_compatible_quadruples": decision.get("capacity", {}).get(split, {}).get("unused_compatible_quadruples"),
                "exact_correct_string_upper_bound": decision.get("capacity", {}).get(split, {}).get("exact_correct_string_upper_bound"),
                "exact_correct_string_preserved": decision.get("capacity", {}).get(split, {}).get("exact_correct_string_preserved"),
                "unavoidable_exact_correct_string_changes": decision.get("capacity", {}).get(split, {}).get("unavoidable_exact_correct_string_changes"),
            }
            for split in primary.SPLIT_SIZES
        },
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("runs/acl2027_dual_interface_balanced_corpus_draft_20261120"),
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--skip-tokenizer-recompute", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    bundle = args.bundle_dir if args.bundle_dir.is_absolute() else repo / args.bundle_dir
    report = args.report or (bundle / "manifest_validation.json")
    if not report.is_absolute():
        report = repo / report
    result = validate_bundle(
        repo, bundle, recompute_tokenization=not args.skip_tokenizer_recompute
    )
    build.atomic_write_bytes(report, build._bytes_json(result))
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    if result["decision"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
