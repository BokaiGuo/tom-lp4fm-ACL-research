# Natural candidate validation integrity audit

The previous audit accepted missing gate dictionaries because Python treats `all([])` as true. It also compared annotator item IDs while allowing a candidate's text or order to drift across sheets. The updated audit checks every required gate against explicit boolean true and matches all stimulus fields to the original blinded template. The validation pack records the template and hidden-key SHA-256 values. A completed gate binds the two validator sheets, the pack decision, the template and the hidden key.

Adjudication checks the same validator and key hashes. It compares returned stimulus fields and validator judgments with the audited originals. Manifest construction checks the adjudicated candidate hash against a decision bound to the supplied human audit. The final scorer checks the manifest decision and reconstructs the expected prompts and candidate records from the adjudicated table before loading the model.

## Operator inputs

- Preserve a blank copy of the original blinded sheet. Run the human audit with `--template`, `--validation-pack-decision`, `--hidden-key` and the two completed validator sheets via `--annotations`.
- Pass the same sheets through two `--validator` arguments to create the adjudication pack and to finalize the returned adjudication.
- Pass `--manifest-decision`, `--human-gate`, `--adjudication-decision` and `--adjudicated-candidates` to the final scorer along with its existing model and manifest inputs.

The checks confirm the relationship among supplied files. Authentic human authorship and independence require the actual annotation process. The genuine human review, rewrite validation, external registration and locked natural scoring remain separate steps. The archived natural evaluation criteria and dataset membership are unchanged.
