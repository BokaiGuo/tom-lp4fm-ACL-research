#!/usr/bin/env python3
"""Build the R2 pseudoword arm of the fresh controlled corpus (tokenizer-only, no inference).

Implements ``measurement_robustness_inference_only.R2_pseudoword_arm`` of
``acl2027_workspace/behavioral_mainline_contract_20261122.json``.

Every world keeps its id, split, topology, template family, and role structure.
Agent names, object nouns, and the four location candidates are replaced by
deterministic pseudowords, and a ``field_label_map.json`` replaces the
typed-table field labels, so source identity is carried only by the status
column and the demonstrations. The output directory is a drop-in
``--corpus-dir`` for the Experiment A and B bank builders.

Pseudoword constraints (all checked in ``lexicon_audit.json``):

* shape C V CC V C (six letters) from a fixed phonotactic inventory, so no two
  distinct words can be substrings of each other;
* not in the English word list (case-insensitive);
* globally unique across the corpus, hence lexicon-disjoint across splits;
* never a single token after a leading space in any panel tokenizer, in the
  form actually rendered (capitalized for names);
* equal token count in the Qwen and Llama tokenizers, the precondition of the
  exact four-tokenizer filler basis;
* each world's four candidate phrases have identical joint-boundary
  continuation lengths (candidate plus newline after ``Answer:``) per tokenizer,
  including any ``--extra-boundary-tokenizer`` (the R5 OLMo tokenizer by
  default), so the arm stays scoreable on the R5 panel.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    from scripts.build_acl2027_fresh_controlled_corpus import (
        CANDIDATE_ROLES,
        digest_json,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        write_jsonl,
    )
except ModuleNotFoundError:  # Direct execution from scripts/.
    from build_acl2027_fresh_controlled_corpus import (  # type: ignore[no-redef]
        CANDIDATE_ROLES,
        digest_json,
        joint_suffix_ids,
        load_panel_tokenizers,
        read_jsonl,
        sha256,
        write_jsonl,
    )

BUILD_ID = "acl2027_r2_pseudoword_corpus_20261122"
SEED = 20261122
ONSETS = tuple("bdfgklmnprstvz")
VOWELS = tuple("aeiou")
MEDIALS = ("nd", "nt", "mp", "rk", "lv", "sk", "rt", "lt", "ns", "rd", "mb", "lk", "st", "rn", "lm", "nk")
CODAS = tuple("nlrstkdm")
# Union of typed-table field labels rendered by the Experiment A and B builders.
FIELD_LABELS = (
    "field",
    "queried_agent",
    "target_object",
    "initial_location",
    "current_reality",
    "other_source_location",
    "object_source_location",
    "queried_agent_observed_relocation",
    "queried_agent_received_later_statement",
    "report_to_other_agent",
    "nearby_storage",
)
NAME_FIELDS = ("queried_agent", "other_agent", "moving_agent")
OBJECT_FIELDS = ("target_object", "irrelevant_object")
SAME_COUNT_PAIR = ("qwen25_7b_instruct", "llama32_3b_instruct")
MAX_DRAWS = 2_000_000


def make_word(rng: random.Random) -> str:
    return rng.choice(ONSETS) + rng.choice(VOWELS) + rng.choice(MEDIALS) + rng.choice(VOWELS) + rng.choice(CODAS)


def is_shape_valid(word: str) -> bool:
    return (len(word) == 6 and word[0] in ONSETS and word[1] in VOWELS and word[2:4] in MEDIALS
            and word[4] in VOWELS and word[5] in CODAS)


def load_english(path: Path) -> set[str]:
    return {line.strip().lower() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()}


class Lexicon:
    """Deterministic pseudoword source with tokenizer constraints."""

    def __init__(self, rng: random.Random, english: set[str], count_fn: Callable[[str], Sequence[int]],
                 same_count_idx: tuple[int, int] | None) -> None:
        self.rng, self.english, self.count_fn, self.same_idx = rng, english, count_fn, same_count_idx
        self.used: set[str] = set()
        self.rejections: Counter[str] = Counter()

    def word(self, capital: bool = False) -> str:
        for _ in range(MAX_DRAWS):
            w = make_word(self.rng)
            if w in self.used:
                self.rejections["duplicate"] += 1
                continue
            if w in self.english:
                self.rejections["english"] += 1
                continue
            form = w.capitalize() if capital else w
            counts = self.count_fn(" " + form)
            if min(counts) < 2:
                self.rejections["single_token"] += 1
                continue
            if self.same_idx and counts[self.same_idx[0]] != counts[self.same_idx[1]]:
                self.rejections["qwen_llama_count_mismatch"] += 1
                continue
            self.used.add(w)
            return form
        raise RuntimeError("pseudoword space exhausted")

    def phrase(self, capital: bool = False) -> str:
        return f"{self.word(capital)} {self.word(capital)}"


def build(repo: Path, corpus_dir: Path, output_dir: Path, panel_path: Path, dict_path: Path,
          tokenizers: Mapping[str, Any] | None = None,
          extra_boundary: Mapping[str, Any] | None = None) -> dict[str, Any]:
    source = corpus_dir / "world_split_manifest.jsonl"
    worlds = read_jsonl(source)
    if tokenizers is None:
        tokenizers = load_panel_tokenizers(repo, json.loads(panel_path.read_text(encoding="utf-8")))
    tok_ids = sorted(tokenizers)
    same_idx = (tuple(tok_ids.index(t) for t in SAME_COUNT_PAIR)
                if all(t in tok_ids for t in SAME_COUNT_PAIR) else None)

    def counts(text: str) -> list[int]:
        return [len(tokenizers[t].encode(text, add_special_tokens=False)) for t in tok_ids]

    boundary_toks = [tokenizers[t] for t in tok_ids] + [extra_boundary[k] for k in sorted(extra_boundary or {})]

    def candidate_signature(phrase: str) -> tuple[int, ...]:
        return tuple(len(joint_suffix_ids(tok, "Answer:", phrase, newline=True)) for tok in boundary_toks)

    lex = Lexicon(random.Random(SEED), load_english(dict_path), counts, same_idx)  # type: ignore[arg-type]
    buckets: dict[tuple[int, ...], list[str]] = defaultdict(list)

    def quadruple() -> list[str]:
        while True:
            p = lex.phrase()
            sig = candidate_signature(p)
            buckets[sig].append(p)
            if len(buckets[sig]) == 4:
                return buckets.pop(sig)

    label_map = {label: f"{lex.word()}_{lex.word()}" for label in FIELD_LABELS}
    out: list[dict[str, Any]] = []
    for w in worlds:
        new = dict(w)
        for field in NAME_FIELDS:
            new[field] = lex.phrase(capital=True)
        for field in OBJECT_FIELDS:
            if field in w:
                new[field] = lex.phrase()
        quad = quadruple()
        new["candidate_answers"] = {role: quad[i] for i, role in enumerate(CANDIDATE_ROLES)}
        new["correct_candidate_string"] = new["candidate_answers"][w["correct_candidate_role"]]
        new["candidate_identity_sha256"] = digest_json(new["candidate_answers"])
        new["lexicon_bank_id"] = f"r2_pseudoword_{w['split']}_v1"
        new["lexical_arm"] = "pseudoword"
        new["natural_lexicon_bank_id"] = w.get("lexicon_bank_id")
        out.append(new)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "world_split_manifest.jsonl", out)
    (output_dir / "field_label_map.json").write_text(
        json.dumps(label_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    audit = audit_lexicon(out, label_map, lex.english, counts, candidate_signature, same_idx)
    audit.update({
        "build_id": BUILD_ID,
        "scope": "tokenizer_only_no_model_weights_no_inference",
        "seed": SEED,
        "tokenizers": tok_ids,
        "extra_boundary_tokenizers": sorted(extra_boundary or {}),
        "rejections": dict(lex.rejections),
        "inputs": {
            "world_split_manifest": {"path": str(source.relative_to(repo)), "sha256": sha256(source)},
            "english_word_list": {"path": str(dict_path), "sha256": sha256(dict_path)},
            "builder": "scripts/build_acl2027_r2_pseudoword_corpus.py",
            "builder_sha256": sha256(Path(__file__).resolve()),
        },
        "outputs": {
            "world_split_manifest.jsonl": sha256(output_dir / "world_split_manifest.jsonl"),
            "field_label_map.json": sha256(output_dir / "field_label_map.json"),
        },
        "notes": [
            "candidate_identity_sha256 is recomputed as digest_json(candidate_answers) over the pseudoword strings.",
            "world_id is preserved so each pseudoword world pairs with its natural-wording world.",
            "Template prose, status column, and question frame stay in English; only names, objects, candidates, "
            "and typed-table field labels change.",
        ],
        "scoring_authorized": False,
        "claim_eligible": False,
    })
    audit["status"] = "PASS" if audit["all_checks_pass"] else "FAIL"
    (output_dir / "lexicon_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
                                                   encoding="utf-8")
    return audit


def world_words(w: Mapping[str, Any]) -> list[str]:
    words = [t for f in NAME_FIELDS + OBJECT_FIELDS if f in w for t in str(w[f]).split()]
    return words + [t for s in w["candidate_answers"].values() for t in s.split()]


def audit_lexicon(worlds: Sequence[Mapping[str, Any]], label_map: Mapping[str, str], english: set[str],
                  counts: Callable[[str], Sequence[int]], candidate_signature: Callable[[str], tuple[int, ...]],
                  same_idx: tuple[int, int] | None) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def check(name: str, failures: list[str], **extra: Any) -> None:
        checks[name] = {"pass": not failures, "failure_count": len(failures), "examples": failures[:5], **extra}

    all_words = [t for w in worlds for t in world_words(w)]
    all_words += [p for v in label_map.values() for p in v.split("_")]
    lower = [t.lower() for t in all_words]
    check("shape_valid", [t for t in lower if not is_shape_valid(t)])
    check("not_english", [t for t in lower if t in english])
    dup = [t for t, n in Counter(lower).items() if n > 1]
    check("globally_unique", dup, word_count=len(lower))

    f = []
    for w in worlds:
        for field in NAME_FIELDS + OBJECT_FIELDS:
            for t in str(w.get(field, "")).split():
                n = counts(" " + t)
                if min(n) < 2:
                    f.append(f"{w['world_id']}/{field}: {t} single token")
                if same_idx and n[same_idx[0]] != n[same_idx[1]]:
                    f.append(f"{w['world_id']}/{field}: {t} qwen/llama count differs")
    check("multi_token_and_qwen_llama_equal", f)

    f, signatures = [], Counter()
    for w in worlds:
        sigs = {candidate_signature(s) for s in w["candidate_answers"].values()}
        if len(sigs) != 1:
            f.append(f"{w['world_id']}: candidate signatures {sorted(sigs)}")
        else:
            signatures[",".join(map(str, next(iter(sigs))))] += 1
        vals = list(w["candidate_answers"].values())
        if len(set(vals)) != 4 or any(a != b and a in b for a in vals for b in vals):
            f.append(f"{w['world_id']}: candidate strings collide")
    check("candidate_joint_boundary_equal_length", f, signature_counts=dict(signatures))

    splits = defaultdict(set)
    for w in worlds:
        splits[w["split"]].update(t.lower() for t in world_words(w))
    names = sorted(splits)
    f = [f"{a}&{b}" for i, a in enumerate(names) for b in names[i + 1:] if splits[a] & splits[b]]
    check("split_lexicon_disjoint", f)

    check("field_labels_complete", [x for x in FIELD_LABELS if x not in label_map])
    return {
        "world_count": len(worlds),
        "rows_by_split": dict(Counter(w["split"] for w in worlds)),
        "field_label_map": dict(label_map),
        "checks": checks,
        "all_checks_pass": all(c["pass"] for c in checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--panel", type=Path,
                        default=Path("results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("runs/acl2027_fresh_controlled_corpus_draft_20261120"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/acl2027_r2_pseudoword_corpus_draft_20261122"))
    parser.add_argument("--english-word-list", type=Path, default=Path("/usr/share/dict/american-english"))
    parser.add_argument("--extra-boundary-tokenizer", type=Path, action="append",
                        default=None, help="local tokenizer dir also required to give equal candidate lengths")
    args = parser.parse_args()
    repo = args.repo.resolve()
    resolve = lambda p: p if p.is_absolute() else repo / p  # noqa: E731
    extra_paths = args.extra_boundary_tokenizer or [
        Path("runs/acl2027_r5_olmo2_panel_draft_20261122/tokenizers/olmo2_7b_base")]
    from transformers import AutoTokenizer
    extra = {str(p): AutoTokenizer.from_pretrained(str(resolve(p)), local_files_only=True) for p in extra_paths}
    audit = build(repo, resolve(args.corpus_dir), resolve(args.output_dir), resolve(args.panel),
                  args.english_word_list.resolve(), extra_boundary=extra)
    print(json.dumps({"status": audit["status"], "world_count": audit["world_count"],
                      "failed_checks": [k for k, v in audit["checks"].items() if not v["pass"]],
                      "rejections": audit["rejections"]}, indent=2))


if __name__ == "__main__":
    main()
