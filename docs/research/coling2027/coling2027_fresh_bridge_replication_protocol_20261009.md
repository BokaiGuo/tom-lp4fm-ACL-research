# Fresh-world and instruction-format bridge replication

Date frozen: 2026-10-09.  Research assets only; no manuscript changes.

## Frozen contrast

The primary four-model bridge used 20 crossed worlds. This replication uses
the item-disjoint worlds `stage58-crossed-00020` through `stage58-crossed-00039`,
one fixed lexical rotation, the same three-token Phi candidate vocabulary, the
same 1,024/2,048-token contexts, complete-sequence scoring, and greedy
decoding. The fresh manifest contains 720 rows and is hashed before scoring.

The instruction-format robustness arm changes only the short-answer wording:

```text
primary:   Give only the location. Do not explain.\nAnswer:
secondary: Respond with the location only.\nAnswer:
```

No model-specific prompt tuning, sampling, temperature, candidate order, or
answer normalization changes are permitted. The secondary arm is a robustness
analysis, not a rescue path for a failed primary result.

## Analysis rule

Run the primary fresh-world arm first for all frozen models. Run the secondary
format arm only after the primary outputs and hashes are frozen. Report world-
cluster bootstrap intervals, mapping coverage, pairwise/full-set/generation
accuracy, score-generation disagreement, and the continuous vulnerability
association. Do not pool the fresh worlds with the original 20-world bridge
until item-disjoint replication has been inspected.

## Current execution state

The fresh source and 720-row three-token manifest are ready and item-disjoint.
Scoring and generation are blocked because the current runtime has no visible
CUDA device (`nvidia-smi` cannot communicate with the driver). No proxy or CPU
result is promoted to evidence.
