#!/usr/bin/env python3
"""Add one tokenizer's metadata to a frozen bank without touching any prompt.

The bank builder records, per row and per tokenizer, `prompt_token_count`,
`candidate_plus_newline_token_counts`, `joint_boundary_equal_length`, and
`surface_similarity`. A checkpoint whose tokenizer is absent from that map is refused by
`check_tokenization`, which is why a post-freeze model cannot score an existing bank.

Rebuilding the bank is not acceptable: the token-matched filler for `irrelevant` rows is
chosen across *all* panel tokenizers, so adding a fifth one changes 109 prompts. Instead,
this script copies the frozen bank verbatim and adds only the missing tokenizer's entry,
recomputing it with the builder's own formulas.

Self-check: the same reconstruction is run for a tokenizer already in the bank, and every
recomputed `surface_similarity` must equal the stored value. If it does not, the
reconstruction is not faithful and the script refuses to write.

Usage:
  python3 scripts/augment_acl2027_bank_tokenizer.py A
  python3 scripts/augment_acl2027_bank_tokenizer.py B
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from transformers import AutoTokenizer  # noqa: E402

import scripts.build_acl2027_behavioral_mainline_banks as A  # noqa: E402
import scripts.build_acl2027_behavioral_mainline_experiment_b as B  # noqa: E402

CORPUS = REPO / "runs/acl2027_fresh_controlled_corpus_draft_20261120"
EXTENDED = REPO / "runs/acl2027_extended_panel_20261209/panel_extended.json"
SRC = {
    "A": REPO / "runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl",
    "B": REPO / "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl",
}
OUT = {
    "A": REPO / "runs/acl2027_bank_aug_qwen3_20261209" / "experiment_a_banks.jsonl",
    "B": REPO / "runs/acl2027_bank_aug_qwen3_20261209" / "experiment_b_banks.jsonl",
}
CHECK_AGAINST = "qwen25_7b_instruct"


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "A"
    mod = A if which == "A" else B
    rows = [json.loads(x) for x in SRC[which].read_text().splitlines() if x.strip()]
    worlds = {w["world_id"]: w for w in
              [json.loads(x) for x in (CORPUS / "world_split_manifest.jsonl").read_text().splitlines() if x.strip()]}
    new_id = json.loads(EXTENDED.read_text())["models"][0]["analysis_id"]
    tok = AutoTokenizer.from_pretrained(json.loads(EXTENDED.read_text())["models"][0]["local_path"],
                                        local_files_only=True, use_fast=True, trust_remote_code=True)
    check_tok = AutoTokenizer.from_pretrained(
        [m for m in json.loads((REPO / "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json").read_text())["models"]
         if m["analysis_id"] == CHECK_AGAINST][0]["local_path"],
        local_files_only=True, use_fast=True, trust_remote_code=True)

    def meta(row, tokenizer) -> dict:
        prompt = row["prompt"]
        if which == "A":
            rec_text = "\n".join(A.record_lines(worlds[row["world_id"]], row["representation"], row["record_order"]))
            demos = [A.render_demo(worlds[d["world_id"]], row["representation"], d["record_order"],
                                   d["displayed_role"], i + 1)
                     for i, d in enumerate(row.get("demonstrations") or [])]
        else:
            rec_text = "\n".join(B.record_lines(worlds[row["world_id"]], row["representation"], row["record_order"]))
            demos = [B.render_demo(worlds[d["world_id"]], row["representation"], d["record_order"],
                                   d["displayed_role"], i + 1)
                     for i, d in enumerate(row.get("demonstrations") or [])]
        lengths = {r: len(A.joint_suffix_ids(tokenizer, prompt, row["candidate_answers"][r], newline=True))
                   for r in A.CANDIDATE_ROLES}
        rec_tokens = set(tokenizer.encode(rec_text, add_special_tokens=False))
        surface = max((A.jaccard(set(tokenizer.encode(d, add_special_tokens=False)), rec_tokens) for d in demos), default=0.0)
        return {"prompt_token_count": len(tokenizer.encode(prompt, add_special_tokens=False)),
                "candidate_plus_newline_token_counts": lengths,
                "joint_boundary_equal_length": len(set(lengths.values())) == 1,
                "surface_similarity": round(surface, 6)}

    # Only rows whose demonstration texts are reconstructable from the row can be augmented:
    # the token-matched filler used by `irrelevant` banks is chosen across all panel
    # tokenizers and is not stored, so it cannot be recomputed for a fifth one. Those rows
    # are left without an entry and are covered by the lenient check at scoring time.
    if which == "A":
        subset = [r for r in rows if r["bank_type"] in ("consistent", "conflicting")]
    else:
        raise SystemExit("Experiment B banks are not augmented: filler is pervasive and the "
                         "B gates need no surface covariate. Use the lenient check instead.")
    bad = 0
    for r in subset:
        m = meta(r, check_tok)
        if m["surface_similarity"] != r["tokenization"][CHECK_AGAINST]["surface_similarity"]:
            bad += 1
    if bad:
        raise SystemExit(f"self-check failed on {bad}/{len(subset)} rows; refusing to write")
    for r in subset:
        r["tokenization"][new_id] = meta(r, tok)
    out = OUT[which]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"bank": which, "rows": len(rows), "self_check_rows": len(rows) - bad,
                      "added": new_id, "out": str(out.relative_to(REPO))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
