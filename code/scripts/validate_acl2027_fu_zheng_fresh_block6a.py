#!/usr/bin/env python3
"""Validate the fresh-corpus Fu--Zheng Block 6A design bundle."""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from scripts.build_acl2027_fresh_controlled_corpus import (
        CANDIDATE_ROLES,
        SPLIT_SIZES,
        TOPOLOGIES,
        digest_json,
        digest_text,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
    )
    from scripts.build_acl2027_fu_zheng_fresh_block6a import (
        ARTIFACT_STATUS,
        BUILD_ID,
        CONTEXT_SUPPORT_LEVELS,
        CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT,
        REPRESENTATIONS,
        SCHEMA_VERSION,
        SENTINEL_PER_TOPOLOGY_PER_SPLIT,
        TASK_DESCRIPTIONS,
        boundary_metadata,
        event_manifest,
        exact_irrelevant_description,
        render_prompt,
        semantic_atoms,
        source_anchor_by_world,
        task_description,
    )
except ModuleNotFoundError:
    from build_acl2027_fresh_controlled_corpus import (
        CANDIDATE_ROLES,
        SPLIT_SIZES,
        TOPOLOGIES,
        digest_json,
        digest_text,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
    )
    from build_acl2027_fu_zheng_fresh_block6a import (
        ARTIFACT_STATUS,
        BUILD_ID,
        CONTEXT_SUPPORT_LEVELS,
        CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT,
        REPRESENTATIONS,
        SCHEMA_VERSION,
        SENTINEL_PER_TOPOLOGY_PER_SPLIT,
        TASK_DESCRIPTIONS,
        boundary_metadata,
        event_manifest,
        exact_irrelevant_description,
        render_prompt,
        semantic_atoms,
        source_anchor_by_world,
        task_description,
    )


def _check(errors: list[str], condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


def _read_required(bundle_dir: Path, errors: list[str]) -> dict[str, Any]:
    names = (
        "manifest_decision.json",
        "subset_manifest.json",
        "block6a_main.jsonl",
        "block6a_no_description_sentinel.jsonl",
        "block6a_context_support.jsonl",
        "notes.txt",
    )
    paths = {name: bundle_dir / name for name in names}
    for name, path in paths.items():
        _check(errors, path.is_file(), f"missing required bundle file: {name}")
    return paths


def validate_bundle(
    repo: Path,
    bundle_dir: Path,
    *,
    recompute_tokenization: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    paths = _read_required(bundle_dir, errors)
    if errors:
        return {"decision": "FAIL", "errors": errors, "bundle_dir": str(bundle_dir)}

    decision = json.loads(paths["manifest_decision.json"].read_text(encoding="utf-8"))
    subset = json.loads(paths["subset_manifest.json"].read_text(encoding="utf-8"))
    main = read_jsonl(paths["block6a_main.jsonl"])
    sentinel = read_jsonl(paths["block6a_no_description_sentinel.jsonl"])
    context = read_jsonl(paths["block6a_context_support.jsonl"])
    all_rows = main + sentinel + context

    _check(errors, decision.get("schema_version") == SCHEMA_VERSION, "schema version mismatch")
    _check(errors, decision.get("build_id") == BUILD_ID, "build ID mismatch")
    _check(errors, decision.get("artifact_status") == ARTIFACT_STATUS, "artifact status mismatch")
    for field in (
        "claim_eligible",
        "scoring_authorized",
        "model_execution_performed",
        "model_weights_loaded",
        "external_preregistration",
    ):
        _check(errors, decision.get(field) is False, f"decision {field} must be false")
    _check(errors, decision.get("inference_only") is True, "decision must be inference-only")
    _check(errors, decision.get("parameter_updates") == 0, "parameter update count must be zero")
    _check(errors, subset.get("claim_eligible") is False, "subset manifest cannot be claim eligible")
    _check(errors, subset.get("scoring_authorized") is False, "subset manifest cannot authorize scoring")

    expected_file_rows = {
        "block6a_main.jsonl": sum(SPLIT_SIZES.values()) * len(REPRESENTATIONS) * len(TASK_DESCRIPTIONS),
        "block6a_no_description_sentinel.jsonl": (
            len(SPLIT_SIZES) * len(TOPOLOGIES) * SENTINEL_PER_TOPOLOGY_PER_SPLIT * len(REPRESENTATIONS)
        ),
        "block6a_context_support.jsonl": (
            len(SPLIT_SIZES)
            * len(TOPOLOGIES)
            * CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT
            * len(REPRESENTATIONS)
            * len(TASK_DESCRIPTIONS)
            * len(CONTEXT_SUPPORT_LEVELS)
        ),
    }
    rows_by_name = {
        "block6a_main.jsonl": main,
        "block6a_no_description_sentinel.jsonl": sentinel,
        "block6a_context_support.jsonl": context,
    }
    for name, rows in rows_by_name.items():
        spec = decision.get("outputs", {}).get(name, {})
        _check(errors, len(rows) == expected_file_rows[name], f"{name}: unexpected actual row count")
        _check(errors, spec.get("rows") == expected_file_rows[name], f"{name}: declared row count mismatch")
        _check(errors, spec.get("sha256") == sha256(paths[name]), f"{name}: SHA-256 mismatch")
    for name in ("subset_manifest.json", "notes.txt"):
        _check(
            errors,
            decision.get("outputs", {}).get(name, {}).get("sha256") == sha256(paths[name]),
            f"{name}: SHA-256 mismatch",
        )

    source_specs = decision.get("source_contracts", {})
    source_paths: dict[str, Path] = {}
    for key in (
        "fresh_manifest_decision",
        "fresh_world_split_manifest",
        "fresh_controlled_corpus",
        "frozen_model_panel",
    ):
        spec = source_specs.get(key, {})
        path = repo / str(spec.get("path", ""))
        source_paths[key] = path
        _check(errors, path.is_file(), f"source contract missing: {key}")
        if path.is_file():
            _check(errors, spec.get("sha256") == sha256(path), f"source contract hash mismatch: {key}")
    if any(not path.is_file() for path in source_paths.values()):
        return {"decision": "FAIL", "errors": errors, "bundle_dir": str(bundle_dir)}

    source_worlds = read_jsonl(source_paths["fresh_world_split_manifest"])
    source_corpus = read_jsonl(source_paths["fresh_controlled_corpus"])
    world_by_id = {str(world["world_id"]): world for world in source_worlds}
    anchors = source_anchor_by_world(source_corpus)
    source_ids = set(world_by_id)
    _check(errors, len(source_worlds) == 360, "source split must contain 360 worlds")
    _check(errors, set(anchors) == source_ids, "source anchor inventory mismatch")

    cell_ids = [str(row.get("cell_id")) for row in all_rows]
    _check(errors, len(cell_ids) == len(set(cell_ids)), "cell IDs are not unique")
    _check(errors, {str(row.get("world_id")) for row in main} == source_ids, "main arm changed world inventory")

    main_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in main:
        main_by_world[str(row.get("world_id"))].append(row)
    expected_main_cells = set(itertools.product(REPRESENTATIONS, TASK_DESCRIPTIONS))
    for world_id in sorted(source_ids):
        rows = main_by_world.get(world_id, [])
        _check(errors, len(rows) == 9, f"{world_id}: main arm must have nine cells")
        _check(
            errors,
            {(row.get("representation"), row.get("task_description")) for row in rows} == expected_main_cells,
            f"{world_id}: main factorial incomplete",
        )
        _check(errors, {row.get("context_support") for row in rows} == {0}, f"{world_id}: main support must be zero")

    sentinel_ids = set(map(str, subset.get("subsets", {}).get("no_description_sentinel", [])))
    context_ids = set(map(str, subset.get("subsets", {}).get("context_support", [])))
    _check(errors, not (sentinel_ids & context_ids), "bounded subsets overlap")
    _check(errors, sentinel_ids <= source_ids and context_ids <= source_ids, "bounded subset includes unknown world")
    _check(errors, {str(row.get("world_id")) for row in sentinel} == sentinel_ids, "sentinel file/subset mismatch")
    _check(errors, {str(row.get("world_id")) for row in context} == context_ids, "context file/subset mismatch")
    for split in SPLIT_SIZES:
        for topology in TOPOLOGIES:
            sentinel_count = sum(
                world_by_id[world_id]["split"] == split and world_by_id[world_id]["topology"] == topology
                for world_id in sentinel_ids
            )
            context_count = sum(
                world_by_id[world_id]["split"] == split and world_by_id[world_id]["topology"] == topology
                for world_id in context_ids
            )
            _check(
                errors,
                sentinel_count == SENTINEL_PER_TOPOLOGY_PER_SPLIT,
                f"sentinel {split}/{topology}: wrong bounded count",
            )
            _check(
                errors,
                context_count == CONTEXT_TARGETS_PER_TOPOLOGY_PER_SPLIT,
                f"context {split}/{topology}: wrong bounded count",
            )

    sentinel_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sentinel:
        sentinel_by_world[str(row.get("world_id"))].append(row)
    for world_id in sentinel_ids:
        rows = sentinel_by_world[world_id]
        _check(errors, len(rows) == len(REPRESENTATIONS), f"{world_id}: sentinel must have three rows")
        _check(errors, {row.get("representation") for row in rows} == set(REPRESENTATIONS), f"{world_id}: sentinel representations incomplete")
        _check(errors, {row.get("task_description") for row in rows} == {"no_description_sentinel"}, f"{world_id}: sentinel description changed")
        _check(errors, {row.get("context_support") for row in rows} == {0}, f"{world_id}: sentinel support changed")

    context_by_world: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in context:
        context_by_world[str(row.get("world_id"))].append(row)
    expected_context_cells = set(itertools.product(REPRESENTATIONS, TASK_DESCRIPTIONS, CONTEXT_SUPPORT_LEVELS))
    ordered_demo_bank = subset.get("context_demo_policy", {}).get("ordered_demo_world_ids", {})
    _check(errors, subset.get("context_demo_policy", {}).get("same_original_source_split_only") is True, "same-split demo policy missing")
    _check(errors, subset.get("context_demo_policy", {}).get("all_context_targets_excluded_from_demo_pool") is True, "context-target exclusion policy missing")
    for world_id in context_ids:
        rows = context_by_world[world_id]
        _check(errors, len(rows) == len(expected_context_cells), f"{world_id}: context factorial wrong size")
        _check(
            errors,
            {(row.get("representation"), row.get("task_description"), row.get("context_support")) for row in rows}
            == expected_context_cells,
            f"{world_id}: context factorial incomplete",
        )
        bank = list(map(str, ordered_demo_bank.get(world_id, [])))
        _check(errors, len(bank) == 4 and len(set(bank)) == 4, f"{world_id}: demo bank must contain four unique worlds")
        _check(errors, not (set(bank) & context_ids), f"{world_id}: context target leaked into demo pool")
        _check(errors, all(demo_id in source_ids for demo_id in bank), f"{world_id}: unknown demo world")
        _check(
            errors,
            all(world_by_id[demo_id]["split"] == world_by_id[world_id]["split"] for demo_id in bank if demo_id in world_by_id),
            f"{world_id}: cross-split demonstration",
        )
        for row in rows:
            support = int(row.get("context_support", -1))
            _check(
                errors,
                list(map(str, row.get("demonstration_world_ids", []))) == bank[:support],
                f"{row.get('cell_id')}: demonstrations are not a nested frozen prefix",
            )

    tokenizers: Mapping[str, Any] = {}
    if recompute_tokenization:
        panel = json.loads(source_paths["frozen_model_panel"].read_text(encoding="utf-8"))
        tokenizers = load_panel_tokenizers(repo, panel)
        _check(errors, sorted(tokenizers) == decision.get("tokenization_contract", {}).get("tokenizer_analysis_ids"), "tokenizer IDs changed")

    for row in all_rows:
        cell = str(row.get("cell_id", "<missing-cell>"))
        world_id = str(row.get("world_id", ""))
        world = world_by_id.get(world_id)
        anchor = anchors.get(world_id)
        if world is None or anchor is None:
            errors.append(f"{cell}: unknown source world")
            continue
        for field in ("claim_eligible", "scoring_authorized", "model_execution_performed", "external_preregistration"):
            _check(errors, row.get(field) is False, f"{cell}: {field} must be false")
        _check(errors, row.get("inference_only") is True, f"{cell}: not inference-only")
        _check(errors, row.get("schema_version") == SCHEMA_VERSION, f"{cell}: schema mismatch")
        _check(errors, row.get("build_id") == BUILD_ID, f"{cell}: build mismatch")
        _check(errors, row.get("artifact_status") == ARTIFACT_STATUS, f"{cell}: status mismatch")
        _check(errors, row.get("split") == world["split"], f"{cell}: source split changed")
        _check(errors, row.get("template_family") == world["template_family"], f"{cell}: template family trace changed")
        _check(errors, row.get("lexicon_bank_id") == world["lexicon_bank_id"], f"{cell}: lexicon trace changed")
        _check(errors, row.get("topology") == world["topology"], f"{cell}: topology changed")
        _check(errors, row.get("query") == anchor["source_query"], f"{cell}: query string changed")
        _check(errors, row.get("query_sha256") == digest_text(str(row.get("query", ""))), f"{cell}: query hash mismatch")
        _check(errors, row.get("candidate_answers") == world["candidate_answers"], f"{cell}: candidate strings changed")
        _check(errors, row.get("candidate_identity_sha256") == world["candidate_identity_sha256"], f"{cell}: candidate identity hash changed")
        _check(errors, row.get("correct_candidate_role") == "queried_belief", f"{cell}: correct role changed")
        _check(errors, row.get("correct_candidate_string") == world["correct_candidate_string"], f"{cell}: correct answer changed")
        _check(errors, row.get("source_anchor_cell_id") == anchor["cell_id"], f"{cell}: source anchor cell changed")
        _check(errors, row.get("source_anchor_prompt_sha256") == anchor["prompt_sha256"], f"{cell}: source anchor hash changed")

        manifest = event_manifest(world)
        atoms = semantic_atoms(manifest)
        _check(errors, row.get("semantic_event_manifest") == manifest, f"{cell}: semantic manifest changed")
        _check(errors, row.get("semantic_event_manifest_sha256") == digest_json(manifest), f"{cell}: semantic manifest hash mismatch")
        _check(errors, row.get("semantic_atoms") == atoms, f"{cell}: semantic atoms changed")
        _check(errors, row.get("semantic_atoms_sha256") == digest_json(atoms), f"{cell}: semantic atom hash mismatch")
        _check(errors, row.get("semantic_equivalence_status") == "mechanically_verified_structural_equivalence", f"{cell}: semantic equivalence status changed")
        for candidate in world["candidate_answers"].values():
            _check(errors, str(candidate) in str(row.get("prompt", "")), f"{cell}: candidate string absent from representation: {candidate}")

        level = str(row.get("task_description"))
        if level == "token_matched_irrelevant":
            expected_description, budget = exact_irrelevant_description(
                tokenizers if recompute_tokenization else _tokenizer_stub_from_row(row),
                task_description("source_complete_operational", manifest),
            ) if recompute_tokenization else (str(row.get("description_text")), row.get("description_budget_construction", {}))
            _check(errors, row.get("description_text") == expected_description, f"{cell}: irrelevant description changed")
            if recompute_tokenization:
                _check(errors, budget.get("exact_all_four_tokenizers") is True, f"{cell}: irrelevant description budget construction failed")
        else:
            expected_description = task_description(level, manifest)
            _check(errors, row.get("description_text") == expected_description, f"{cell}: description text changed")

        demo_ids = list(map(str, row.get("demonstration_world_ids", [])))
        demos = [(world_by_id[demo_id], anchors[demo_id]) for demo_id in demo_ids if demo_id in world_by_id]
        if len(demos) != len(demo_ids):
            errors.append(f"{cell}: unresolved demonstration world")
            continue
        expected_prompt = render_prompt(
            world,
            anchor,
            str(row.get("representation")),
            str(row.get("description_text")),
            demos,
        )
        _check(errors, row.get("prompt") == expected_prompt, f"{cell}: rendered prompt mismatch")
        _check(errors, row.get("prompt_sha256") == digest_text(expected_prompt), f"{cell}: prompt hash mismatch")

        if recompute_tokenization:
            expected_meta, boundary_pass, boundary_errors = boundary_metadata(
                tokenizers, expected_prompt, world["candidate_answers"]
            )
            _check(errors, row.get("tokenization_by_model") == expected_meta, f"{cell}: tokenization metadata mismatch")
            _check(errors, row.get("candidate_boundary_pass_all_four") == boundary_pass, f"{cell}: candidate boundary decision mismatch")
            _check(errors, row.get("candidate_boundary_errors") == boundary_errors, f"{cell}: candidate boundary errors changed")
            _check(errors, boundary_pass, f"{cell}: candidate boundary audit failed")
            reference_prompt = render_prompt(
                world,
                anchor,
                str(row.get("representation")),
                task_description("source_complete_operational", manifest),
                demos,
            )
            reference_counts = {
                analysis_id: len(tokenizer.encode(reference_prompt, add_special_tokens=False))
                for analysis_id, tokenizer in sorted(tokenizers.items())
            }
            observed_counts = {
                analysis_id: int(meta["prompt_token_count"])
                for analysis_id, meta in expected_meta.items()
            }
            _check(errors, row.get("reference_source_complete_prompt_token_counts") == reference_counts, f"{cell}: reference prompt token counts changed")
            if level in {"source_complete_operational", "token_matched_irrelevant"}:
                _check(errors, observed_counts == reference_counts, f"{cell}: exact four-tokenizer prompt budget mismatch")
                _check(errors, row.get("exact_token_budget_match_all_four") is True, f"{cell}: exact budget flag must be true")
            else:
                _check(errors, row.get("exact_token_budget_match_all_four") is None, f"{cell}: nonmatched arm must use null budget flag")
            _check(errors, row.get("row_scoring_eligible_after_future_authorization") is True, f"{cell}: mechanically valid row marked ineligible")

    manifest_hashes_by_world: dict[str, set[str]] = defaultdict(set)
    query_hashes_by_world: dict[str, set[str]] = defaultdict(set)
    candidate_hashes_by_world: dict[str, set[str]] = defaultdict(set)
    correct_by_world: dict[str, set[str]] = defaultdict(set)
    for row in all_rows:
        world_id = str(row.get("world_id"))
        manifest_hashes_by_world[world_id].add(str(row.get("semantic_event_manifest_sha256")))
        query_hashes_by_world[world_id].add(str(row.get("query_sha256")))
        candidate_hashes_by_world[world_id].add(str(row.get("candidate_identity_sha256")))
        correct_by_world[world_id].add(str(row.get("correct_candidate_string")))
    for world_id in source_ids:
        _check(errors, len(manifest_hashes_by_world[world_id]) == 1, f"{world_id}: semantic manifest varies across cells")
        _check(errors, len(query_hashes_by_world[world_id]) == 1, f"{world_id}: query varies across cells")
        _check(errors, len(candidate_hashes_by_world[world_id]) == 1, f"{world_id}: candidates vary across cells")
        _check(errors, len(correct_by_world[world_id]) == 1, f"{world_id}: correct answer varies across cells")

    result = {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "decision": "PASS" if not errors else "FAIL",
        "errors": errors,
        "bundle_dir": str(bundle_dir),
        "recomputed_tokenization": recompute_tokenization,
        "counts": {
            "main_rows": len(main),
            "sentinel_rows": len(sentinel),
            "context_rows": len(context),
            "total_rows": len(all_rows),
            "source_worlds": len(source_ids),
            "sentinel_worlds": len(sentinel_ids),
            "context_target_worlds": len(context_ids),
            "candidate_boundary_failures": sum(not bool(row.get("candidate_boundary_pass_all_four")) for row in all_rows),
            "token_budget_failures": sum(row.get("exact_token_budget_match_all_four") is False for row in all_rows),
        },
        "authorization_boundary": "Validation of a local claim-ineligible, scoring-unauthorized design artifact; no empirical result.",
    }
    return result


def _tokenizer_stub_from_row(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unreachable compatibility helper for the skip-tokenization branch."""
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("runs/acl2027_fu_zheng_fresh_block6a_draft_20261120"),
    )
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--skip-tokenization", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    bundle = args.bundle_dir if args.bundle_dir.is_absolute() else repo / args.bundle_dir
    print(
        "Validating semantic equivalence, bounded subset isolation, original split preservation, "
        "prompt hashes, exact token budgets, and four-tokenizer joint candidate boundaries."
    )
    result = validate_bundle(repo, bundle, recompute_tokenization=not args.skip_tokenization)
    if args.report is not None:
        report = args.report if args.report.is_absolute() else repo / args.report
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    raise SystemExit(0 if result["decision"] == "PASS" else 1)


if __name__ == "__main__":
    main()
