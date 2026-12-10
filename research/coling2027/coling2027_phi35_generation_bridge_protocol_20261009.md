# Phi-3.5 complete-sequence to option-free generation bridge

Date frozen: 2026-10-09, before any Phi-3.5 score or generation was produced.

## Scientific question

The existing controlled bridge is model-conditional: Qwen2.5-7B-Instruct and
Mistral-7B-Instruct-v0.3 pass the frozen output-level hidden-failure gate, while
Llama-3.2-3B-Instruct does not. This independent fourth-architecture test asks
whether that heterogeneity persists in Phi-3.5-mini-instruct. It tests the
relationship between complete candidate-set scores and option-free output; it
does not test or restore a universal candidate-provenance effect.

## Frozen assets

- Model: `microsoft/Phi-3.5-mini-instruct`, immutable upstream revision
  `2fe192450127e6a83f7441aef6e3ca586c338b77`.
- Local snapshot:
  `runs/coling2027_frozen_model_panel_20261008/phi35_model`.
- Snapshot acceptance: config, tokenizer model, and both weight shards match
  the upstream byte sizes and SHA-256 values recorded in
  `results/coling2027/candidate_set_program_20261008/frozen_model_panel.json`;
  the snapshot has also passed an offline bfloat16 CUDA forward.
- Frozen manifest:
  `runs/coling2027_phi35_generation_bridge_20261009/manifest.jsonl`.
- Manifest SHA-256:
  `1e5d366222a7893fbf131f194f10e1f46dc532eef7479312e048a97108606b0a`.
- Manifest-decision SHA-256:
  `57a0f1a1d2594dc0013125707a52ee0e9784eb4a82c029e2dd49107e8ca00b0a`.

The manifest contains 720 unique rows, 120 parent groups, and 20 crossed
worlds. It preserves the three typed-conflict topologies, both exact context
lengths (1,024 and 2,048 model tokens), three linguistic axes, and both arms.
The eight candidate realizations are the already-frozen `red/blue/green/black/
metal/wood/glass/stone box` mapping. Because Phi's tokenizer emits an explicit
leading-space token, every candidate is exactly three tokens; all four
candidates are scored as complete sequences.

## Frozen scoring and generation interfaces

Candidate scoring uses unquantized bfloat16 weights. Each candidate is appended
independently and receives the sum of all three autoregressive token log
probabilities. Candidate strings are never presented as a multiple-choice list.

Generation uses the same interface as the previously frozen bridge: replace the
final bare `Answer:` with `Give only the location. Do not explain.\nAnswer:`,
then greedy decode with one beam, no sampling, and at most four new tokens. A
generation maps only when its first non-empty line exactly contains one complete
candidate phrase; zero matches are unmapped and multiple matches are ambiguous.
No model-specific prompt tuning is allowed.

## Estimands, uncertainty, and gate

Report mapping coverage, binary complete-sequence accuracy, joint wrong-source
generation incidence, wrong-source generation conditional on binary sequence
correctness, the corresponding 1.5-odds high-margin estimand, source
decomposition, and sequence-argmax/generation agreement. Intervals use 20,000
bootstrap resamples of the 20 crossed worlds; rows and surface variants are not
independent units.

Phi passes only if:

1. exact generation mapping coverage is at least 95%;
2. the lower 95% bound for wrong-source generation conditional on binary
   sequence correctness exceeds 5%; and
3. the corresponding high-margin lower bound exceeds 5%.

The four-architecture conjunction passes only if all four named profiles pass
their identical frozen gates. A Phi failure is evidence of model-conditioned
scope, not grounds for changing the threshold or prompt.

## Claim boundary

Passing supports only a named-profile result on controlled location stories.
It does not establish natural-benchmark validity, held-out cross-dataset
prediction, internal source routing, human-like theory of mind, or unrestricted
model-family generality. The P6/P7 natural experiments remain locked until
genuine human construction, two-validator agreement, and third-human
adjudication pass their preregistered gates.
