# Stage 66: Exact Balanced Answer-Label Verdict

## Outcome

Stage 66 validates the prespecified measurement gate in
Qwen2.5-7B-Instruct. Across 11,520 scored prompts and 40 independent worlds,
8.92% of rows are binary-correct but typed-wrong. The world-bootstrap 95%
interval is [7.88%, 10.01%], whose lower bound is above zero.

This result uses eight cyclic label rotations. Within every frozen source
prompt, each typed role receives each of `bin`, `case`, `closet`, `crate`,
`locker`, `pouch`, `tray`, and `vase` exactly once. All labels are single-token
under the scored checkpoint. Score IDs, prompt hashes, and the frozen manifest
align exactly.

## Secondary topology results

| Axis | Mean topology effect | 95% world-bootstrap interval | Holm-adjusted p | Verdict |
|---|---:|---:|---:|---|
| Description order | +7.035 | [+6.546, +7.528] | 0.000030 | Pass |
| Reference form | -0.511 | [-1.010, -0.002] | 0.028180 | Diagnostic only |
| Negation/evidence | +3.984 | [+3.491, +4.481] | 0.000030 | Pass |

The description-order and negation/evidence effects keep their prespecified
directions at both 1,024 and 2,048 tokens and under every label rotation.
Reference form is reported as a diagnostic because it was not a primary or
secondary transport gate.

## Evidence integrity

- Complete score rows: 11,520/11,520.
- Independent worlds: 40.
- Parent-by-rotation groups: 1,920.
- Exact global and per-source role-token balance: passed.
- Full audit rerun: all CSV, JSON, PDF, PNG, and SVG artifacts are byte-stable
  across two consecutive builds.
- Repository validation after the audit change: 46 passed, 2 skipped.
- Standalone figures were visually inspected; labels are complete and the
  topology legend does not obscure the curves.

## Claim boundary

Allowed: in the named Qwen2.5-7B-Instruct checkpoint, the
binary-correct/typed-wrong gap and the two prespecified topology effects survive
the exact cyclic answer-label balance intervention.

Not allowed: all lexical confounds are eliminated, arbitrary vocabularies will
behave identically, the result identifies an internal causal source-selection
mechanism, or it transports across model families. Stage 67 tests the last
boundary directly with Llama-3.2-3B-Instruct.

This is an internal research verdict. No manuscript or submission package was
modified.
