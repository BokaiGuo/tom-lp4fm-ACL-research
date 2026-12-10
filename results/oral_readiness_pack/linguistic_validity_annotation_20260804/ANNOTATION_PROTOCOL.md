# Linguistic validity audit protocol

This audit asks whether each blinded pair preserves the latent event world and answer target while changing the intended linguistic dimension. It is a stimulus audit, not a human-processing experiment.

1. Annotate independently. Do not open `hidden_pair_key.csv`.
2. Judge each text as written; ignore model behavior and expected experimental outcomes.
3. `event_state_preserved` asks whether the same entities, movements, observations, and reports occur.
4. `answer_target_preserved` asks whether the question requests the same character/object/location relation.
5. `source_identity_preserved` asks whether who saw, moved, or reported each fact remains recoverable and unchanged.
6. Commitment judgments concern how strongly the wording presents the embedded proposition as established, not whether the described event world differs.
7. Mark `exclude_pair=1` only for a concrete grammatical, reference, scope, or semantic defect and explain it in `comment`.

Two completed independent sheets are required. A third is used to resolve disagreements or replace an incomplete sheet. The hidden key is opened only after sheets are frozen.
