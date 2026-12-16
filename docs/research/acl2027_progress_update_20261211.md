# ACL 2027 research progress update — 2026-12-11

This snapshot supersedes the 2026-11-22 progress note. It records the
current research state without changing the submitted LP4FM manuscript.
Unless explicitly stated otherwise, the evidence below is
`real_data_exploratory_pilot` and is not claim-eligible. The mainline locked
test has not been scored.

## Engineering and integrity repairs

- Restored the active test boundary so archived historical tests are not
  collected as duplicate modules.
- Repaired stale hash dependencies across the frozen inference-only design,
  activation scorer, and gate contracts.
- Verified the active repository suite: `532 passed, 2 skipped`.
- Found and corrected a real estimand bug in the Stage-52 N0 audit. The first
  audit used only `role_decoy`, while the frozen Stage-52 gate uses
  `joint - 0.5 * (role + object)` before the construction interaction. Under
  the corrected topology formula, the post-hoc residual is positive on score,
  probability, rank, and top-1 scales. This correction invalidates the earlier
  negative diagnostic but does not convert the reused data into confirmation.
- Completed a 120-world Qwen2.5-7B activation engineering run: 960 behavioral
  rows and 56 residual/MLP activation arrays, bf16, no parameter updates, no
  OOM. The run remains exploratory.

## Main behavioral result

The strongest replicated finding is now a source-competition boundary:

> Frozen instruction-tuned models can extract each information source
> correctly and still fail to weight those sources by the relation licensed by
> the task.

Across discovery, validation, and the source-lattice locked split, arbitration
failure rates were:

| Model | discovery | validation | locked split |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 0.64 | 0.58 | 0.58 |
| Llama-3.2-3B-Instruct | 0.33 | 0.18 | 0.30 |
| Mistral-7B-Instruct-v0.3 | 0.11 | 0.18 | 0.08 |
| Phi-3.5-mini-instruct | 0.05 | 0.03 | 0.05 |

Placement-only accuracy is 1.00 in all twelve model-by-split cells. Naming a
second licensed candidate sharply lowers queried-belief selection for some
checkpoints. Naming a token-matched non-candidate location does not.

The candidate-destination probe further shows that the displacement follows
whichever licensed candidate the move sentence names. It is not specifically
reality capture, and strong lexical-overlap explanations are refuted by the
noun-overlap control.

## Mainline gate results

### Gate A1: demonstration benefit

Consistent demonstrations beat relation-shuffled and irrelevant controls for
Qwen2.5, Llama, and Mistral. Phi fails because the irrelevant control is
better than the consistent bank.

### Gate C1: representation transfer

The demonstration advantage transfers to the held-out compact-symbolic
representation for Qwen2.5 and Mistral, but not Llama. Phi is not evaluated
because its A1 prerequisite failed.

### Gate A2: scalar policy separation

`C_sep` fails for all four frozen models. Its coefficient changes sign across
checkpoints and its apparent Qwen effect is a bank-type detector rather than a
within-bank predictor. The proposed scalar explanation is therefore refuted
as specified.

### Gate B1: binary-to-ternary composition

B1 fails for all four frozen models, with two distinct failure modes:

- Qwen and Llama perform below the prior and frequently ignore or copy from
  demonstrations.
- Mistral and Phi beat surface counting/position heuristics but do not
  distinguish themselves from copying the intermediate term or using the
  zero-shot prior.

The result does not support a universal “models cannot compose” claim. It
supports the narrower conclusion that none of the tested checkpoints composes
above every frozen rival explanation.

## Explicit instruction and checkpoint dependence

The two-sided mask probe shows that the four frozen models do not reliably
follow licence polarity. Qwen3-8B, added post-freeze, does separate the two
instructions in the intended direction (`0.533` versus `0.008`). Its neutral
control is also strong, so this is evidence of checkpoint-dependent
repairability rather than a general capability frontier.

## Mechanism status

No mechanism intervention has passed its selectivity control:

- mean ablation: neutral damage is comparable to target damage;
- attention knockout: the matched control exceeds the target effect;
- path patching: only four usable rows, with high variance and no reliable
  own-world advantage.

The competition account is therefore behavioral. Decodability or large
activation associations are not treated as source-routing evidence.

## Current paper path

The evidence supports a measurement-and-refutation paper:

1. exact source extraction can coexist with licence-weighting failure;
2. the failure requires competition from a licensed candidate;
3. its magnitude and repairability are checkpoint-dependent;
4. two natural explanations—scalar policy separation and universal
   compositional application—fail their preregistered gates.

It does not yet support an oral/best-paper mechanism claim.

## Remaining hard gates

1. external immutable timestamping and formal scoring authorization;
2. claim-eligible fresh scoring and intervention runs;
3. a selective causal mechanism result;
4. genuine human validation on natural benchmark candidate sets;
5. larger-model and multilingual coverage;
6. cross-dataset prediction and decision-utility validation.

The compact JSON summaries in `evidence/acl2027_20261211/` are copied from the
local result tree. Raw score files, activation tensors, model weights, and
large generated banks remain local and are intentionally excluded from Git.

