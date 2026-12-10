#!/usr/bin/env python3
"""Build a blinded 120-pair linguistic validity audit from frozen stimuli."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


CONTRASTS = (
    ("active_unembedded", "passive_unembedded", "voice", "same"),
    ("active_unembedded", "local_reportative", "source_attribution", "B_weaker"),
    ("active_unembedded", "local_factive", "source_attribution_and_commitment", "B_stronger"),
    ("passive_unembedded", "passive_local_reportative", "source_attribution", "B_weaker"),
    ("passive_unembedded", "passive_local_factive", "source_attribution_and_commitment", "B_stronger"),
    ("local_reportative", "local_factive", "commitment", "B_stronger"),
)


def read_rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=5301)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    rows = read_rows(manifest_path)
    canonical = [
        row for row in rows
        if row["linguistic_arm"] == "affirmative_direct"
    ]
    by_item: dict[str, list[dict[str, object]]] = {}
    for row in canonical:
        by_item.setdefault(str(row["crossed_item_id"]), []).append(row)
    items = sorted(by_item)
    if len(items) != 20:
        raise SystemExit(f"Expected 20 crossed items, found {len(items)}")

    rng = random.Random(args.seed)
    public_rows: list[dict[str, object]] = []
    key_rows: list[dict[str, object]] = []
    for item_index, item in enumerate(items):
        candidates = sorted(
            by_item[item],
            key=lambda row: (
                str(row["pressure_type"]),
                int(row["context_target_tokens"]),
                str(row["stage52_story_form"]),
            ),
        )
        pressure_keys = sorted({
            (str(row["pressure_type"]), int(row["context_target_tokens"]))
            for row in candidates
        })
        pressure, length = pressure_keys[item_index % len(pressure_keys)]
        forms = {
            str(row["stage52_story_form"]): row
            for row in candidates
            if row["pressure_type"] == pressure and int(row["context_target_tokens"]) == length
        }
        for contrast_index, (left, right, dimension, commitment) in enumerate(CONTRASTS):
            pair_id = f"LVA-{item_index + 1:02d}-{contrast_index + 1:02d}"
            swap = bool(rng.getrandbits(1))
            a_form, b_form = (right, left) if swap else (left, right)
            a, b = forms[a_form], forms[b_form]
            public_rows.append({
                "pair_id": pair_id,
                "text_A": a["target_block"],
                "text_B": b["target_block"],
                "grammaticality_A_1to5": "",
                "grammaticality_B_1to5": "",
                "event_state_preserved_yes_no_uncertain": "",
                "answer_target_preserved_yes_no_uncertain": "",
                "source_identity_preserved_yes_no_uncertain": "",
                "pronoun_recoverability_A_1to5": "",
                "pronoun_recoverability_B_1to5": "",
                "commitment_A_vs_B_Astronger_Bstronger_same_uncertain": "",
                "primary_changed_dimension_voice_source_commitment_multiple_other_uncertain": "",
                "unintended_truth_condition_change_0_1": "",
                "unintended_scope_change_0_1": "",
                "unintended_reference_change_0_1": "",
                "discourse_incoherence_A_0_1": "",
                "discourse_incoherence_B_0_1": "",
                "exclude_pair_0_1": "",
                "comment": "",
            })
            expected_commitment = commitment
            if swap:
                expected_commitment = {
                    "B_weaker": "A_weaker",
                    "B_stronger": "A_stronger",
                    "same": "same",
                }[commitment]
            key_rows.append({
                "pair_id": pair_id,
                "crossed_item_id": item,
                "pressure_type": pressure,
                "context_target_tokens": length,
                "form_A": a_form,
                "form_B": b_form,
                "expected_primary_dimension": dimension,
                "expected_commitment_relation": expected_commitment,
                "candidate_answers_json": a["candidate_answers_json"],
                "crossed_latent_signature": a["crossed_latent_signature"],
            })

    rng.shuffle(public_rows)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "blinded_annotation_sheet.csv", public_rows)
    write_csv(output / "hidden_pair_key.csv", key_rows)
    for annotator in ("A", "B", "C"):
        write_csv(output / f"annotator_{annotator}.csv", public_rows)

    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    decision = {
        "decision": "linguistic_validity_annotation_pack_ready",
        "n_pairs": len(public_rows),
        "n_crossed_items": len(items),
        "n_contrasts_per_item": len(CONTRASTS),
        "manifest_sha256": manifest_hash,
        "blinding_seed": args.seed,
        "primary_gate": {
            "minimum_completed_annotators": 2,
            "minimum_nonexcluded_pair_rate": 0.9,
            "minimum_event_state_preservation_rate": 0.9,
            "minimum_answer_target_preservation_rate": 0.95,
            "minimum_source_identity_preservation_rate": 0.9,
            "minimum_mean_grammaticality": 4.0,
        },
        "allowed_now": "Use the pack for stimulus-validity auditing; it is not a human psycholinguistic experiment.",
        "forbidden_now": "Do not inspect hidden_pair_key.csv while annotating or infer human processing from these judgments.",
    }
    (output / "annotation_pack_decision.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    (output / "ANNOTATION_PROTOCOL.md").write_text(
        """# Linguistic validity audit protocol

This audit asks whether each blinded pair preserves the latent event world and answer target while changing the intended linguistic dimension. It is a stimulus audit, not a human-processing experiment.

1. Annotate independently. Do not open `hidden_pair_key.csv`.
2. Judge each text as written; ignore model behavior and expected experimental outcomes.
3. `event_state_preserved` asks whether the same entities, movements, observations, and reports occur.
4. `answer_target_preserved` asks whether the question requests the same character/object/location relation.
5. `source_identity_preserved` asks whether who saw, moved, or reported each fact remains recoverable and unchanged.
6. Commitment judgments concern how strongly the wording presents the embedded proposition as established, not whether the described event world differs.
7. Mark `exclude_pair=1` only for a concrete grammatical, reference, scope, or semantic defect and explain it in `comment`.

Two completed independent sheets are required. A third is used to resolve disagreements or replace an incomplete sheet. The hidden key is opened only after sheets are frozen.
""",
        encoding="utf-8",
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
