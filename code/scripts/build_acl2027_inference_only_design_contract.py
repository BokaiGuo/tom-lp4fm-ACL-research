#!/usr/bin/env python3
"""Deterministically refresh hashes in the ACL 2027 design contract.

The contract is the semantic source.  This builder only refreshes repository
file hashes and re-derives checkpoint identity hashes from the already frozen
model-panel manifest.  It never authorizes scoring, changes thresholds, marks a
gate, or fabricates an external registration timestamp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

try:
    from scripts.validate_acl2027_inference_only_design_contract import (
        DEFAULT_CONTRACT,
        REPO_ROOT,
        load_contract,
        sha256_file,
        validate_contract,
    )
except ModuleNotFoundError:  # Direct execution adds scripts/, not repo root, to sys.path.
    from validate_acl2027_inference_only_design_contract import (  # type: ignore[no-redef]
        DEFAULT_CONTRACT,
        REPO_ROOT,
        load_contract,
        sha256_file,
        validate_contract,
    )


def _resolve_repo_file(repo_root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe repository path: {relative!r}")
    resolved = (repo_root / path).resolve()
    resolved.relative_to(repo_root.resolve())
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def _refresh_reference(reference: dict[str, Any], repo_root: Path) -> None:
    path = _resolve_repo_file(repo_root, reference["path"])
    reference["sha256"] = sha256_file(path)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _assert_fail_closed(payload: dict[str, Any]) -> None:
    if payload.get("status") != "draft_frozen_locally":
        raise ValueError("builder accepts only status=draft_frozen_locally")
    claim = payload.get("claim_policy", {})
    expected_false = (
        "result_claims_allowed",
        "scoring_authorized",
        "activation_extraction_authorized",
        "intervention_authorized",
    )
    for key in expected_false:
        if claim.get(key) is not False:
            raise ValueError(f"builder refuses a contract with claim_policy.{key} != false")
    if claim.get("external_timestamp") is not None or claim.get("external_registry_url") is not None:
        raise ValueError("builder cannot refresh a contract that claims external registration")
    if payload.get("splits", {}).get("scoring_authorized") is not False:
        raise ValueError("builder refuses splits.scoring_authorized != false")
    if payload.get("power_contract", {}).get("scoring_authorized") is not False:
        raise ValueError("builder refuses power_contract.scoring_authorized != false")
    if payload.get("scoring_contract", {}).get("scoring_authorized") is not False:
        raise ValueError("builder refuses scoring_contract.scoring_authorized != false")


def refresh_contract(payload: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Return a hash-refreshed deep copy without changing scientific semantics."""
    refreshed = json.loads(json.dumps(payload))
    _assert_fail_closed(refreshed)

    for field in ("protocol", "literature", "registry"):
        _refresh_reference(refreshed[field], repo_root)

    models = refreshed["models"]
    _refresh_reference(models["panel_manifest"], repo_root)
    panel_path = _resolve_repo_file(repo_root, models["panel_manifest"]["path"])
    panel = _load_json(panel_path)
    panel_models = {
        item["analysis_id"]: item
        for item in panel.get("models", [])
        if isinstance(item, dict) and isinstance(item.get("analysis_id"), str)
    }
    for checkpoint in models["checkpoints"]:
        analysis_id = checkpoint["analysis_id"]
        if analysis_id not in panel_models:
            raise ValueError(f"checkpoint missing from frozen model panel: {analysis_id}")
        source = panel_models[analysis_id]
        for field in ("model_id", "revision"):
            if checkpoint.get(field) != source.get(field):
                raise ValueError(
                    f"contract/model-panel identity mismatch for {analysis_id}.{field}: "
                    f"{checkpoint.get(field)!r} != {source.get(field)!r}"
                )
        if source.get("substitution_allowed") is not False:
            raise ValueError(f"frozen panel unexpectedly permits substitution: {analysis_id}")
        hashes = source.get("local_fingerprint", {}).get("local_files_sha256", {})
        if not isinstance(hashes, dict):
            raise ValueError(f"missing local file hashes for {analysis_id}")
        config_hash = hashes.get("config.json")
        tokenizer_hash = hashes.get("tokenizer.json") or hashes.get("tokenizer.model")
        if not isinstance(config_hash, str) or not isinstance(tokenizer_hash, str):
            raise ValueError(f"missing config/tokenizer identity hash for {analysis_id}")
        checkpoint["config_sha256"] = config_hash
        checkpoint["tokenizer_sha256"] = tokenizer_hash

    for artifact in refreshed["input_artifacts"]:
        _refresh_reference(artifact, repo_root)

    split_manifest = _resolve_repo_file(
        repo_root, refreshed["splits"]["membership_manifest_path"]
    )
    refreshed["splits"]["membership_manifest_sha256"] = sha256_file(split_manifest)

    power_simulation = _resolve_repo_file(
        repo_root, refreshed["power_contract"]["simulation_path"]
    )
    refreshed["power_contract"]["simulation_sha256"] = sha256_file(power_simulation)

    errors = validate_contract(refreshed, repo_root, verify_hashes=True)
    if errors:
        formatted = "\n".join(f"- {error}" for error in errors)
        raise ValueError(f"refreshed contract failed validation:\n{formatted}")
    return refreshed


def render_contract(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; fail if the checked-in contract has stale hashes.",
    )
    args = parser.parse_args()

    source_path = args.contract.resolve()
    output_path = (args.output or args.contract).resolve()
    source = load_contract(source_path)
    refreshed = refresh_contract(source, args.repo_root.resolve())
    rendered = render_contract(refreshed)
    rendered_hash = hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    if args.check:
        current = source_path.read_text(encoding="utf-8")
        fresh = current == rendered
        report = {
            "status": "PASS" if fresh else "FAIL",
            "contract": str(source_path),
            "hashes_current": fresh,
            "expected_sha256": rendered_hash,
        }
        print(json.dumps(report, indent=2) + "\n", end="")
        return 0 if fresh else 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    report = {
        "status": "PASS",
        "contract": str(output_path),
        "sha256": rendered_hash,
        "semantic_status": refreshed["status"],
        "scoring_authorized": refreshed["claim_policy"]["scoring_authorized"],
        "external_timestamp": refreshed["claim_policy"]["external_timestamp"],
    }
    print(json.dumps(report, indent=2) + "\n", end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
