from __future__ import annotations

import copy
import json
import shutil
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_acl2027_fresh_controlled_corpus import (  # noqa: E402
    CANDIDATE_COMPONENTS,
    FACTOR_LEVELS,
    SPLIT_SIZES,
    allocate_candidate_quadruples,
    component_disjointness_errors,
    fractional_factorial_runs,
    render_prompt,
    validate_fractional_factorial,
    world_record,
)
from scripts.validate_acl2027_fresh_controlled_corpus import (  # noqa: E402
    validate_bundle,
)


BUNDLE = ROOT / "runs/acl2027_fresh_controlled_corpus_draft_20261120"


class WhitespaceTokenizer:
    """Tiny deterministic tokenizer for builder unit tests only."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        normalized = text.replace("\n", " \n ")
        return [index + 1 for index, _ in enumerate(normalized.split())]


def test_fractional_factorial_is_l8_balanced_and_pairwise_orthogonal() -> None:
    runs = fractional_factorial_runs()
    assert validate_fractional_factorial(runs) == []
    assert len(runs) == 8
    for factor, levels in FACTOR_LEVELS.items():
        counts = Counter(run["factors"][factor] for run in runs)
        assert counts == Counter({levels[0]: 4, levels[1]: 4})
    for left_index, left in enumerate(FACTOR_LEVELS):
        for right in list(FACTOR_LEVELS)[left_index + 1 :]:
            counts = Counter((run["factors"][left], run["factors"][right]) for run in runs)
            assert len(counts) == 4
            assert set(counts.values()) == {2}


def test_curated_candidate_components_are_split_disjoint() -> None:
    assert component_disjointness_errors() == []
    for component in ("adjectives", "nouns"):
        sets = {
            split: set(values[component]) for split, values in CANDIDATE_COMPONENTS.items()
        }
        assert sets["discovery"].isdisjoint(sets["validation"])
        assert sets["discovery"].isdisjoint(sets["locked_test"])
        assert sets["validation"].isdisjoint(sets["locked_test"])


def test_candidate_allocator_is_deterministic_unique_and_fail_closed() -> None:
    tokenizers = {f"model_{index}": WhitespaceTokenizer() for index in range(4)}
    first, audit_first = allocate_candidate_quadruples("discovery", 20, tokenizers)
    second, audit_second = allocate_candidate_quadruples("discovery", 20, tokenizers)
    assert first == second
    assert audit_first == audit_second
    phrases = [phrase for group in first for phrase in group]
    assert len(phrases) == len(set(phrases)) == 80
    assert all(len(group) == 4 for group in first)

    try:
        allocate_candidate_quadruples("discovery", 10_000, tokenizers)
    except RuntimeError as exc:
        assert "no output is licensed" in str(exc)
    else:  # pragma: no cover - protects the fail-closed contract
        raise AssertionError("candidate allocator did not fail closed")


def test_world_keeps_candidates_fixed_across_all_eight_prompts() -> None:
    phrases = ("amber cabinet", "azure cupboard", "beige locker", "black drawer")
    world = world_record("discovery", 0, phrases)
    prompts = [render_prompt(world, run["factors"]) for run in fractional_factorial_runs()]
    assert len(set(prompts)) == 8
    assert all(prompt.endswith("Answer:") for prompt in prompts)
    for prompt in prompts:
        for candidate in world["candidate_answers"].values():
            assert candidate in prompt
    assert world["correct_candidate_string"] == world["candidate_answers"]["queried_belief"]


def test_emitted_full_bundle_passes_structural_and_tokenizer_validation() -> None:
    assert BUNDLE.is_dir(), "run the deterministic corpus builder before the test suite"
    result = validate_bundle(ROOT, BUNDLE, recompute_tokenization=True)
    assert result["decision"] == "PASS", result["errors"][:20]
    assert result["counts"] == {
        "worlds": 360,
        "rows": 2880,
        "splits": dict(SPLIT_SIZES),
        "tokenizers_recomputed": 4,
    }


def test_validator_detects_hash_and_authorization_tampering(tmp_path: Path) -> None:
    assert BUNDLE.is_dir(), "run the deterministic corpus builder before the test suite"
    copied = tmp_path / "bundle"
    shutil.copytree(BUNDLE, copied)
    corpus_path = copied / "fresh_controlled_corpus.jsonl"
    rows = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines()]
    rows[0] = copy.deepcopy(rows[0])
    rows[0]["scoring_authorized"] = True
    corpus_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    result = validate_bundle(ROOT, copied, recompute_tokenization=False)
    assert result["decision"] == "FAIL"
    assert any("SHA-256 mismatch" in error for error in result["errors"])
    assert any("scoring authorized" in error for error in result["errors"])
