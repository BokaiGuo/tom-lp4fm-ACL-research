#!/usr/bin/env python3
"""Audit dual-interface tokenizer feasibility of the ACL 2027 phrase banks.

This is a tokenizer-only, non-claim diagnostic.  It never loads model weights
and never modifies the frozen corpus, contracts, registry, or design.  For
each split, it groups every phrase in the existing curated adjective-noun
pool by its exact 16-dimensional continuation-length signature:

    four frozen tokenizers x {raw causal, official chat template}
                           x {no terminator, newline terminator}.

The signature must be stable at two deterministic, exact corpus prompts from
every template family in the split.  A phrase with a prompt-dependent length
signature is excluded from capacity.  Missing official templates and any
prompt-prefix retokenization are hard failures: no output is written.

The official-template boundary derivation is deliberately equivalent to the
one in ``run_acl2027_discovery_interface_diagnostic.py`` but is implemented
locally so that this audit has no dependency on model-execution code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_acl2027_fresh_controlled_corpus import (  # noqa: E402
    CANDIDATE_COMPONENTS,
    TEMPLATE_FAMILIES,
    load_panel_tokenizers,
)


SCHEMA_VERSION = "acl2027_dual_interface_candidate_bank_feasibility_v1"
BUILD_ID = "acl2027_dual_interface_candidate_bank_feasibility_20261120"
FROZEN_CHAT_DATE = "26 Jul 2024"
ASSISTANT_SENTINEL = "__ACL2027_DUAL_BANK_SENTINEL_32C1D5B7__"
INTERFACES = ("raw_causal", "official_chat_template")
TERMINATIONS = ("no_terminator", "newline_terminator")
REPRESENTATIVES_PER_TEMPLATE_FAMILY = 2
QUADRUPLE_SIZE = 4
SPLIT_REQUIREMENTS = {
    "discovery": {"unique_phrases": 480, "quadruples": 120},
    "validation": {"unique_phrases": 240, "quadruples": 60},
    "locked_test": {"unique_phrases": 720, "quadruples": 180},
}


class FeasibilityAuditError(RuntimeError):
    """Raised when a fail-closed tokenizer or source invariant is violated."""


@dataclass(frozen=True)
class Boundary:
    interface: str
    rendered_text: str
    token_ids: tuple[int, ...]
    candidate_separator: str
    template_sha256: str | None
    assistant_postfix_sha256: str


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise FeasibilityAuditError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            rows.append(value)
    return rows


def _as_token_ids(value: Any) -> tuple[int, ...]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or any(not isinstance(item, int) for item in value):
        raise FeasibilityAuditError("Tokenizer did not return a flat integer token list")
    return tuple(int(item) for item in value)


def render_boundary(tokenizer: Any, prompt: str, interface: str) -> Boundary:
    """Render one exact candidate boundary, failing closed on ambiguity."""

    if interface == "raw_causal":
        return Boundary(
            interface=interface,
            rendered_text=prompt,
            token_ids=tuple(tokenizer.encode(prompt, add_special_tokens=False)),
            candidate_separator=" ",
            template_sha256=None,
            assistant_postfix_sha256=hashlib.sha256(b"").hexdigest(),
        )
    if interface != "official_chat_template":
        raise FeasibilityAuditError(f"Unknown interface: {interface}")
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        raise FeasibilityAuditError("Frozen tokenizer has no official chat template")

    messages = [{"role": "user", "content": prompt}]
    kwargs = {"tools": None, "date_string": FROZEN_CHAT_DATE}
    rendered = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
    )
    rendered_repeat = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
    )
    if rendered != rendered_repeat:
        raise FeasibilityAuditError("Official chat-template rendering is nondeterministic")
    if rendered.count(prompt) != 1:
        raise FeasibilityAuditError(
            "Official chat rendering did not preserve the exact corpus prompt once"
        )
    official_ids = _as_token_ids(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors=None,
            **kwargs,
        )
    )
    reencoded = tuple(tokenizer.encode(rendered, add_special_tokens=False))
    if official_ids != reencoded:
        raise FeasibilityAuditError(
            "Official chat-template ids differ from exact rendered-string encoding"
        )

    completed = str(
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": ASSISTANT_SENTINEL},
            ],
            tokenize=False,
            add_generation_prompt=False,
            **kwargs,
        )
    )
    if completed.count(ASSISTANT_SENTINEL) != 1:
        raise FeasibilityAuditError(
            "Official chat rendering did not preserve a unique assistant sentinel"
        )
    sentinel_start = completed.index(ASSISTANT_SENTINEL)
    completed_prefix = completed[:sentinel_start]
    if not completed_prefix.startswith(rendered):
        raise FeasibilityAuditError(
            "Official assistant completion does not extend its generation prefix"
        )
    separator = completed_prefix[len(rendered) :]
    postfix = completed[sentinel_start + len(ASSISTANT_SENTINEL) :]
    return Boundary(
        interface=interface,
        rendered_text=rendered,
        token_ids=official_ids,
        candidate_separator=separator,
        template_sha256=hashlib.sha256(str(template).encode("utf-8")).hexdigest(),
        assistant_postfix_sha256=hashlib.sha256(postfix.encode("utf-8")).hexdigest(),
    )


def _batch_encode(
    tokenizer: Any, texts: Sequence[str], *, batch_size: int
) -> list[tuple[int, ...]]:
    encoded: list[tuple[int, ...]] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        value = tokenizer(
            chunk,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        input_ids = value["input_ids"] if isinstance(value, Mapping) else value.input_ids
        if len(input_ids) != len(chunk):
            raise FeasibilityAuditError("Batch tokenizer changed the number of sequences")
        encoded.extend(tuple(int(token) for token in row) for row in input_ids)
    return encoded


def candidate_suffixes(
    tokenizer: Any,
    boundary: Boundary,
    phrases: Sequence[str],
    termination: str,
    *,
    batch_size: int,
) -> list[tuple[int, ...]]:
    """Return joint-boundary suffix ids and reject every prefix retokenization."""

    if termination not in TERMINATIONS:
        raise FeasibilityAuditError(f"Unknown termination: {termination}")
    terminator = "\n" if termination == "newline_terminator" else ""
    texts = [
        boundary.rendered_text + boundary.candidate_separator + phrase + terminator
        for phrase in phrases
    ]
    encoded = _batch_encode(tokenizer, texts, batch_size=batch_size)
    prefix = boundary.token_ids
    suffixes: list[tuple[int, ...]] = []
    for phrase, joint in zip(phrases, encoded, strict=True):
        if joint[: len(prefix)] != prefix:
            raise FeasibilityAuditError(
                f"{boundary.interface}/{termination} retokenizes the exact prompt "
                f"prefix for phrase {phrase!r}"
            )
        suffix = joint[len(prefix) :]
        if not suffix:
            raise FeasibilityAuditError(
                f"{boundary.interface}/{termination} gives an empty continuation "
                f"for phrase {phrase!r}"
            )
        suffixes.append(suffix)
    return suffixes


def curated_phrases(split: str) -> list[str]:
    components = CANDIDATE_COMPONENTS[split]
    phrases = sorted(
        f"{adjective} {noun}"
        for adjective in components["adjectives"]
        for noun in components["nouns"]
    )
    if len(phrases) != len(set(phrases)):
        raise FeasibilityAuditError(f"{split}: curated phrase pool is not unique")
    return phrases


def select_representative_prompts(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Select first/last exact prompt per family from the frozen current corpus."""

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        split = str(row.get("split"))
        family = str(row.get("template_family"))
        if split not in SPLIT_REQUIREMENTS:
            raise FeasibilityAuditError(f"Unexpected corpus split: {split!r}")
        if family not in TEMPLATE_FAMILIES[split]:
            raise FeasibilityAuditError(
                f"{split}: unexpected template family {family!r}"
            )
        prompt = str(row.get("prompt", ""))
        observed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if observed != row.get("prompt_sha256"):
            raise FeasibilityAuditError(
                f"{row.get('cell_id')}: frozen prompt SHA-256 mismatch"
            )
        if not prompt.endswith("Answer:"):
            raise FeasibilityAuditError(
                f"{row.get('cell_id')}: exact prompt does not end at Answer:"
            )
        grouped[(split, family)].append(dict(row))

    selected: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLIT_REQUIREMENTS}
    for split, families in TEMPLATE_FAMILIES.items():
        for family in families:
            candidates = sorted(
                grouped.get((split, family), []),
                key=lambda row: (
                    str(row.get("world_id")),
                    int(row.get("fractional_run", 0)),
                    str(row.get("cell_id")),
                ),
            )
            unique: list[dict[str, Any]] = []
            seen: set[str] = set()
            for row in candidates:
                prompt_sha = str(row["prompt_sha256"])
                if prompt_sha not in seen:
                    unique.append(row)
                    seen.add(prompt_sha)
            if len(unique) < REPRESENTATIVES_PER_TEMPLATE_FAMILY:
                raise FeasibilityAuditError(
                    f"{split}/{family}: fewer than two distinct current-corpus prompts"
                )
            picks = [unique[0], unique[-1]]
            for rank, row in zip(("first", "last"), picks, strict=True):
                selected[split].append(
                    {
                        "selection_rank": rank,
                        "template_family": family,
                        "cell_id": str(row["cell_id"]),
                        "world_id": str(row["world_id"]),
                        "fractional_run": int(row["fractional_run"]),
                        "prompt": str(row["prompt"]),
                        "prompt_sha256": str(row["prompt_sha256"]),
                    }
                )
    return selected


def signature_dimensions(tokenizer_ids: Sequence[str]) -> list[str]:
    return [
        f"{analysis_id}__{interface}__{termination}"
        for analysis_id in tokenizer_ids
        for interface in INTERFACES
        for termination in TERMINATIONS
    ]


def _selected_quadruples(
    banks: Mapping[str, Any], split: str
) -> list[tuple[str, str, str, str]]:
    raw = banks.get("banks", {}).get(split, {}).get("selected_quadruples", [])
    output: list[tuple[str, str, str, str]] = []
    for index, values in enumerate(raw):
        if not isinstance(values, list) or len(values) != QUADRUPLE_SIZE:
            raise FeasibilityAuditError(
                f"{split}: malformed selected quadruple at index {index}"
            )
        group = tuple(str(value) for value in values)
        if len(set(group)) != QUADRUPLE_SIZE:
            raise FeasibilityAuditError(
                f"{split}: non-unique selected quadruple at index {index}"
            )
        output.append(group)
    expected = SPLIT_REQUIREMENTS[split]["quadruples"]
    if len(output) != expected:
        raise FeasibilityAuditError(
            f"{split}: current bank has {len(output)} quadruples, expected {expected}"
        )
    return output


def audit_split(
    split: str,
    phrases: Sequence[str],
    representatives: Sequence[Mapping[str, Any]],
    tokenizers: Mapping[str, Any],
    current_quadruples: Sequence[tuple[str, str, str, str]],
    *,
    batch_size: int,
) -> dict[str, Any]:
    tokenizer_ids = sorted(tokenizers)
    dimensions = signature_dimensions(tokenizer_ids)
    signatures_by_phrase: dict[str, list[tuple[int, ...]]] = {
        phrase: [] for phrase in phrases
    }
    boundary_records: list[dict[str, Any]] = []
    newline_not_append_only = 0
    newline_sequences = 0

    for representative in representatives:
        prompt = str(representative["prompt"])
        values: list[list[int]] = [[] for _ in phrases]
        boundary_summary: dict[str, Any] = {
            key: representative[key]
            for key in (
                "selection_rank",
                "template_family",
                "cell_id",
                "world_id",
                "fractional_run",
                "prompt_sha256",
            )
        }
        boundary_summary["models"] = {}
        for analysis_id in tokenizer_ids:
            tokenizer = tokenizers[analysis_id]
            model_summary: dict[str, Any] = {}
            for interface in INTERFACES:
                boundary = render_boundary(tokenizer, prompt, interface)
                by_termination: dict[str, list[tuple[int, ...]]] = {}
                for termination in TERMINATIONS:
                    by_termination[termination] = candidate_suffixes(
                        tokenizer,
                        boundary,
                        phrases,
                        termination,
                        batch_size=batch_size,
                    )
                    for phrase_index, suffix in enumerate(by_termination[termination]):
                        values[phrase_index].append(len(suffix))
                no_term = by_termination["no_terminator"]
                newline = by_termination["newline_terminator"]
                not_append = sum(
                    int(with_newline[: len(without)] != without)
                    for without, with_newline in zip(no_term, newline, strict=True)
                )
                newline_not_append_only += not_append
                newline_sequences += len(phrases)
                model_summary[interface] = {
                    "prefix_token_count": len(boundary.token_ids),
                    "candidate_separator_sha256": hashlib.sha256(
                        boundary.candidate_separator.encode("utf-8")
                    ).hexdigest(),
                    "candidate_separator_repr": repr(boundary.candidate_separator),
                    "chat_template_sha256": boundary.template_sha256,
                    "assistant_postfix_sha256": boundary.assistant_postfix_sha256,
                    "newline_not_append_only_phrases": not_append,
                }
            boundary_summary["models"][analysis_id] = model_summary
        for phrase, signature in zip(phrases, values, strict=True):
            if len(signature) != len(dimensions):
                raise FeasibilityAuditError(
                    f"{split}: internal signature width mismatch for {phrase!r}"
                )
            signatures_by_phrase[phrase].append(tuple(signature))
        boundary_records.append(boundary_summary)

    stable: dict[str, tuple[int, ...]] = {}
    unstable: dict[str, list[tuple[int, ...]]] = {}
    for phrase, observed in signatures_by_phrase.items():
        unique = sorted(set(observed))
        if len(unique) == 1:
            stable[phrase] = unique[0]
        else:
            unstable[phrase] = unique

    groups: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for phrase, signature in stable.items():
        groups[signature].append(phrase)
    group_summaries: list[dict[str, Any]] = []
    available_quadruples = 0
    usable_unique_phrases = 0
    for signature in sorted(groups):
        members = sorted(groups[signature])
        quadruples = len(members) // QUADRUPLE_SIZE
        usable = quadruples * QUADRUPLE_SIZE
        available_quadruples += quadruples
        usable_unique_phrases += usable
        group_summaries.append(
            {
                "signature": list(signature),
                "stable_phrase_count": len(members),
                "available_quadruples": quadruples,
                "usable_unique_phrases": usable,
                "remainder_phrases": len(members) - usable,
                "phrase_members_sha256": digest_json(members),
                "phrase_examples": members[: min(8, len(members))],
                "phrases": members,
            }
        )

    current_compatible = 0
    current_stable_phrases: set[str] = set()
    equal_current_quadruples_by_dimension = {
        dimension: 0 for dimension in dimensions
    }
    for quadruple in current_quadruples:
        signatures = [stable.get(phrase) for phrase in quadruple]
        if all(signature is not None for signature in signatures):
            current_stable_phrases.update(quadruple)
            if len(set(signatures)) == 1:
                current_compatible += 1
            for dimension_index, dimension in enumerate(dimensions):
                if len(
                    {
                        signature[dimension_index]
                        for signature in signatures
                        if signature is not None
                    }
                ) == 1:
                    equal_current_quadruples_by_dimension[dimension] += 1

    requirement = SPLIT_REQUIREMENTS[split]
    sufficient = (
        available_quadruples >= requirement["quadruples"]
        and usable_unique_phrases >= requirement["unique_phrases"]
    )
    return {
        "split": split,
        "required": requirement,
        "curated_pool_unique_phrases": len(phrases),
        "curated_pool_sha256": digest_json(sorted(phrases)),
        "representative_prompt_count": len(representatives),
        "template_family_count": len({r["template_family"] for r in representatives}),
        "signature_dimension_count": len(dimensions),
        "stable_signature_phrases": len(stable),
        "unstable_signature_phrases": len(unstable),
        "unstable_phrase_sha256": digest_json(sorted(unstable)),
        "unstable_phrase_examples": [
            {
                "phrase": phrase,
                "observed_signatures": [list(value) for value in unstable[phrase]],
            }
            for phrase in sorted(unstable)[:20]
        ],
        "signature_group_count": len(groups),
        "available_usable_unique_phrases": usable_unique_phrases,
        "available_quadruples": available_quadruples,
        "unique_phrase_slack": usable_unique_phrases - requirement["unique_phrases"],
        "quadruple_slack": available_quadruples - requirement["quadruples"],
        "capacity_requirement_passed": sufficient,
        "current_bank": {
            "selected_unique_phrases": len(
                {phrase for quadruple in current_quadruples for phrase in quadruple}
            ),
            "selected_stable_phrases": len(current_stable_phrases),
            "selected_quadruples": len(current_quadruples),
            "dual_interface_compatible_quadruples": current_compatible,
            "dual_interface_compatibility_rate": (
                current_compatible / len(current_quadruples)
                if current_quadruples
                else 0.0
            ),
            "all_current_quadruples_compatible": current_compatible
            == len(current_quadruples),
            "equal_length_quadruples_by_signature_dimension": (
                equal_current_quadruples_by_dimension
            ),
        },
        "newline_audit": {
            "sequences_checked": newline_sequences,
            "not_append_only": newline_not_append_only,
            "append_only_is_not_a_capacity_requirement": True,
        },
        "signature_groups": group_summaries,
        "representative_boundaries": boundary_records,
    }


def build_audit(
    repo: Path,
    panel_path: Path,
    corpus_path: Path,
    banks_path: Path,
    *,
    batch_size: int,
) -> dict[str, Any]:
    if batch_size < 1:
        raise FeasibilityAuditError("batch_size must be positive")
    panel = json.loads(panel_path.read_text(encoding="utf-8"))
    banks = json.loads(banks_path.read_text(encoding="utf-8"))
    rows = read_jsonl(corpus_path)
    if len(rows) != 2880:
        raise FeasibilityAuditError(
            f"Current fresh corpus has {len(rows)} rows; expected exactly 2880"
        )
    representatives = select_representative_prompts(rows)
    tokenizers = load_panel_tokenizers(repo, panel)
    if sorted(tokenizers) != [
        "llama32_3b_instruct",
        "mistral7b_instruct_v03",
        "phi35_mini_instruct",
        "qwen25_7b_instruct",
    ]:
        raise FeasibilityAuditError("Frozen tokenizer panel identity set changed")

    # Preflight every official template before beginning a split.  This makes a
    # missing template a hard failure rather than a zero-capacity observation.
    for analysis_id, tokenizer in sorted(tokenizers.items()):
        if not getattr(tokenizer, "chat_template", None):
            raise FeasibilityAuditError(
                f"{analysis_id}: frozen tokenizer has no official chat template"
            )

    split_results: dict[str, Any] = {}
    for split in SPLIT_REQUIREMENTS:
        print(
            f"Auditing {split}: exact phrase signatures across four tokenizers, "
            "raw/chat boundaries, newline/no-newline, and eight current prompts.",
            flush=True,
        )
        phrases = curated_phrases(split)
        split_results[split] = audit_split(
            split,
            phrases,
            representatives[split],
            tokenizers,
            _selected_quadruples(banks, split),
            batch_size=batch_size,
        )

    dimensions = signature_dimensions(sorted(tokenizers))
    overall_capacity_passed = all(
        result["capacity_requirement_passed"] for result in split_results.values()
    )
    all_current_quadruples_compatible = all(
        result["current_bank"]["all_current_quadruples_compatible"]
        for result in split_results.values()
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "build_id": BUILD_ID,
        "artifact_type": "tokenizer_only_dual_interface_candidate_bank_feasibility_audit",
        "artifact_status": "diagnostic_only_not_a_scientific_gate",
        "claim_eligible": False,
        "scientific_gate_verdict": None,
        "scoring_authorized": False,
        "model_weights_loaded": False,
        "model_inference_performed": False,
        "training_performed": False,
        "parameter_updates_performed": False,
        "current_corpus_modified": False,
        "contracts_modified": False,
        "registry_modified": False,
        "design_modified": False,
        "source_inputs": {
            "frozen_model_panel": {
                "path": str(panel_path.relative_to(repo)),
                "sha256": sha256(panel_path),
            },
            "fresh_controlled_corpus": {
                "path": str(corpus_path.relative_to(repo)),
                "sha256": sha256(corpus_path),
                "rows": len(rows),
            },
            "candidate_phrase_banks": {
                "path": str(banks_path.relative_to(repo)),
                "sha256": sha256(banks_path),
            },
        },
        "method": {
            "interfaces": list(INTERFACES),
            "terminations": list(TERMINATIONS),
            "signature_dimensions": dimensions,
            "signature_dimension_count": len(dimensions),
            "signature_stability_requirement": (
                "identical exact suffix-token length vector at both deterministic "
                "representatives of every current-corpus template family"
            ),
            "representative_selection": (
                "lexicographically first and last distinct prompt by "
                "(world_id,fractional_run,cell_id) within each split/template family"
            ),
            "representatives_per_template_family": REPRESENTATIVES_PER_TEMPLATE_FAMILY,
            "fail_closed_on_missing_official_template": True,
            "fail_closed_on_any_prefix_retokenization": True,
            "quadruple_size": QUADRUPLE_SIZE,
        },
        "requirements": SPLIT_REQUIREMENTS,
        "split_results": split_results,
        "summary": {
            "hard_failure_count": 0,
            "overall_capacity_requirement_passed": overall_capacity_passed,
            "all_current_quadruples_dual_interface_compatible": (
                all_current_quadruples_compatible
            ),
            "interpretation": (
                "Capacity PASS means the existing curated pools can be deterministically "
                "re-grouped into the required number of dual-interface length-matched "
                "quadruples. It does not authorize scoring or alter the current corpus."
                if overall_capacity_passed
                else
                "Capacity FAIL means at least one existing curated pool cannot supply its "
                "required dual-interface length-matched bank under this frozen audit."
            ),
        },
        "authorization_boundary": (
            "This output is a tokenizer-only feasibility diagnostic. It loads no model "
            "weights, performs no inference or training, modifies no frozen research "
            "artifact, supplies no scientific gate verdict, and cannot support a model-"
            "behavior claim."
        ),
    }


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _resolve(repo: Path, path: Path) -> Path:
    return path if path.is_absolute() else repo / path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path(
            "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"
        ),
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(
            "runs/acl2027_fresh_controlled_corpus_draft_20261120/"
            "fresh_controlled_corpus.jsonl"
        ),
    )
    parser.add_argument(
        "--banks",
        type=Path,
        default=Path(
            "runs/acl2027_fresh_controlled_corpus_draft_20261120/"
            "candidate_phrase_banks.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/acl2027/dual_interface_candidate_bank_feasibility_20261120/"
            "feasibility_audit.json"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    repo = args.repo.resolve()
    panel = _resolve(repo, args.panel)
    corpus = _resolve(repo, args.corpus)
    banks = _resolve(repo, args.banks)
    output = _resolve(repo, args.output)

    print(
        "Tokenizer-only diagnostic: testing whether existing curated phrase pools "
        "can support dual raw/chat candidate banks without model inference.",
        flush=True,
    )
    payload = build_audit(
        repo,
        panel,
        corpus,
        banks,
        batch_size=args.batch_size,
    )
    atomic_write_json(output, payload)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
