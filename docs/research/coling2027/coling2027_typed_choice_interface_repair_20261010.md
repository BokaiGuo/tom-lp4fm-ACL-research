# Typed-choice interface repair (research-only)

## Result

The controlled 720-row Qwen2.5-7B-Instruct bridge was replayed on CUDA with a new `query_source_typed_choices` interface. Each row presents the four candidate locations in a deterministic per-stimulus random order, tags them as `BELIEF`, `ACTUAL`, `OTHER`, or `DISTRACTOR`, and requests only the queried-belief choice. The frozen score columns and input CSV were not changed.

The replay produced 720/720 mapped rows and 0/720 generation errors. This held separately for all three topologies: object-decoy (240/240), role-decoy (240/240), and role-object-decoy (240/240). One row emitted the typed label `BELIEF`; the parser now treats typed labels as a valid mapping rather than an unmapped free-form continuation.

An anti-leakage probe removed the phrase “select the BELIEF option” while retaining the typed candidate labels. On 40 held probe rows per topology it yielded queried-belief outputs of 24/40 (object-decoy), 40/40 (role-decoy), and 39/40 (role-object-decoy). Thus the zero-error result is specifically an explicit target-interface intervention; the neutral typed-label interface does not yet support a universal reasoning claim.

A fixed-order neutral probe raised object-decoy to 29/40 while leaving role-decoy and role-object-decoy at 40/40. The factor result isolates the residual negative: candidate order has a modest effect, but the dominant failure is semantic reality-versus-belief competition in object-decoy. The factor table is in `qwen_typed_choice_interface_factor_probe_20261010.json`.

A less leaky information-state wording (“not from omniscient reality”) performed 12/40, 40/40, and 38/40. Thus a generic epistemic reminder is insufficient; the effective repair must expose the typed target explicitly, which is an interface intervention rather than a neutral evaluation prompt.

The machine-readable verdict is `results/coling2027/fresh_bridge_replication_20261009/qwen_typed_choices_target_v2_repair_verdict.json`; the merged evidence hash is recorded there and in the environment lock.

## Commands

```bash
python3 scripts/run_typed_generation_bridge.py \
  --input runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_scores.csv \
  --expected-input-sha256 b3faec83d28e4290c3b0bf12b6958848e7b1bb2f532ca9886d2d8f9ceaaf250b \
  --output runs/coling2027_fresh_bridge_replication_20261009/qwen25_7b_query_aligned_stage69_20world_typed_choices_target_generations.csv \
  --max-new-tokens 8 --batch-size 4 --num-beams 1 \
  --instruction-variant query_source_typed_choices
```

The raw generation replay used the local frozen Qwen snapshot with GPU offload and completed 720 rows. The v2 merged artifact is retained as a derived analysis asset; it does not replace the frozen score profile or any formal gate.

## Interpretation boundary

This is a successful interface repair for the named checkpoint and the 20-world controlled bridge. It diagnoses the negative free-form result as a source-selection/output-interface failure that can be removed by an explicitly typed candidate interface. The anti-leakage probe shows that removing the explicit target label brings back object-decoy errors, so this should be treated as a targeted engineering repair, not a universal reasoning law. It does not establish natural-benchmark validity, cross-model universality, or a preregistered universal law, and it does not erase the original hidden-failure result from the frozen profile.
