# Stage 68: Exact-Balanced Source-Identifiability Verdict

## Outcome

Standard belief-versus-reality accuracy substantially overstates typed source
control even after exact cyclic answer-label balance.

| Model | Binary correct | Typed-source correct | Hidden wrong-source | Hidden among binary-correct |
|---|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | 66.12% | 57.20% | 8.92% | 13.50% |
| Llama-3.2-3B-Instruct | 67.42% | 40.54% | 26.88% | 39.87% |

The hidden wrong-source 40-world intervals remain [7.88%, 10.01%] for Qwen
and [25.24%, 28.46%] for Llama. Thus two checkpoints with similar binary
accuracy can differ sharply in whether the queried-belief source actually wins
the four-way competition.

## Error-source decomposition

Among rows counted as binary-correct:

- Qwen: queried belief wins 86.50%, another agent wins 12.80%, and the object
  distractor wins 0.70%.
- Llama: queried belief wins 60.13%, another agent wins 39.32%, the object
  distractor wins 0.44%, and ties account for 0.12%.

The dominant hidden failure is therefore other-agent capture, not reality. This
is exactly the distinction that binary belief-versus-reality scoring cannot
observe.

## Matched examples

Two deterministic examples use identical prompts and exact label rotations.
Both checkpoints are binary-correct, but their four-way source winners differ:
one example is Qwen typed-correct/Llama other-agent capture, and the other is
Llama typed-correct/Qwen other-agent capture. They are illustrative and were
selected only after the aggregate analysis by a frozen clarity rule.

## Evidence integrity

- 11,520 rows per model, 40 worlds, and eight rotations.
- Unique score IDs, exact score-manifest ID alignment, and prompt hashes aligned
  against the manifest in both models.
- Aggregate hidden rates reproduce the frozen Stage 66 and Stage 67 decisions.
- CSV, Markdown, PDF, SVG, PNG, and decision artifacts are byte-stable across
  two consecutive builds.
- Repository validation: 46 passed, 2 skipped.

## Claim boundary

Allowed: under the tested exact-balanced forced-choice interface, standard
binary accuracy hides typed wrong-source capture in the named Qwen and Llama
checkpoints.

Not allowed: internal causal source selection, natural-language prevalence,
arbitrary-vocabulary invariance, universal model-family generality, or a causal
interpretation of the between-model rate difference.

This is an internal research verdict. No manuscript or submission package was
modified.
