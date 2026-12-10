# Figure 1 data anchors

## A–B: world, query, and candidate map

- Source: `results/coling2027/stage58_independent_topology_20260930/stage58_crossed_pressure_source.jsonl`
- World: `stage58-crossed-00000`
- Events: Noah puts the shell in the case while Ethan watches; Noah leaves; Sophia moves the shell to the closet; Sophia tells Ethan that the shell is in the vase; the locker is an unrelated mention.
- Query: `Where will Noah look for the shell?`
- Candidate provenance: queried belief = `case`; reality = `closet`; other agent = `vase`; object-linked distractor = `locker`.
- Evidence status: frozen experimental manifest.

## C: visible partial ordering

- Source: `results/coling2027/lexical_prior_debias_20260930/lexical_debias_row_results.csv`
- Profile and row family: Llama-3.2-3B-Instruct, `stage58-crossed-00000`, role-decoy, description-order rows.
- Anchored relations: queried belief outranks reality (`binary_correct = 1`); the other-agent candidate is the winner (`typed_correct = 0`, `hidden_wrong_source = 1`, `winner = other_agent`).
- Visible relation: `VASE` wins while `CASE > CLOSET`; `LOCKER` is shown as audited but is not assigned an unsupported place in a total ranking.
- Exact probabilities: intentionally absent; this source does not supply them in the audit table used here.
- Evidence status: observed qualitative relation used as an explanatory example, not an aggregate estimate.

## D: controlled replay and claim boundary

- Sources: `sections/methods.tex`; the description-order arms in `stage44_linguistic_pressure_stimuli.jsonl`; `sections/results.tex`.
- Fixed factors: event record, question, and candidate strings.
- Changed factor: frozen role-first versus state-first instruction construction.
- Direction: explicitly marked as profile-conditional; the marker reordering is schematic and carries no numeric effect-size claim.
- Evidence status: experimental-design schematic plus manuscript-level conclusion boundary.

