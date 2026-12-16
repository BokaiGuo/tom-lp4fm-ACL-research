# FANToM belief--source consistency protocol

Date frozen: 2026-10-06, before inspecting any FANToM model scores.

## Scientific question

The existing synthetic task shows that a model can prefer the queried-belief
answer over reality while still preferring a competitor tied to another typed
source.  FANToM tests the strongest remaining alternative: that this gap is an
artifact of the synthetic four-candidate construction.

FANToM does not supply four typed belief answers, so this study does not invent
them.  It compares two measurements already supported by the benchmark:

1. first-order BeliefQ correctness between the official correct and wrong
   answers; and
2. correctness of every official per-character information-accessibility
   binary question for the same set.

The primary estimand is the proportion of BeliefQ-correct sets whose complete
per-character accessibility graph is nevertheless wrong.  Errors are separated
into **false attribution of access** (gold `no`, predicted `yes`) and **missed
access** (gold `yes`, predicted `no`).  These are descriptive error categories,
not claims about an internal source representation.

## Frozen data and independent unit

- Official FANToM v1 JSON SHA-256:
  `6a898e95df9fa48608232e45a8eb8f531e4d633aaf1a023a2b910991a6bc7c6e`.
- Official archive SHA-256:
  `1d08dfa0ea474c7f83b9bc7e3a7b466eab25194043489dd618b4c5223e1253a4`.
- 870 unique sets from 253 conversations.
- Primary false-belief pool: 642 first-order inaccessible sets.
- Accessible control pool: 228 first-order accessible sets.
- The independent sampling and resampling unit is `conv_id`, never an
  individual set or per-character question.

The main run uses full context so the complete per-character graph is defined.
The official short-context convention drops binary labels marked `no:long`; a
short-context analysis is therefore a coverage-matched robustness check, not a
complete-graph replacement.

## Frozen scoring

Qwen2.5-7B-Instruct is the first model because it directly connects the new
benchmark to the existing primary checkpoint.  Each semantic decision is
presented twice, once with the correct answer under A and once under B.  We sum
autoregressive log probabilities for the label sequence and average the two
correct-minus-wrong semantic margins.  A task is correct iff this average is
strictly positive.  This makes fixed A/B preference insufficient for success.

The first execution is a real-model smoke test covering both accessibility
conditions and at least one multi-character set.  It validates model loading,
chat-template rendering, candidate tokenization, context length, checkpointing,
and rotation pairing only.  It is not scientific evidence.  The full frozen
run covers all 870 sets without changing prompts, labels, or decision rules.

## Source-data audit and exclusions

Per-person binary information-accessibility labels are the primary graph
surface.  They cover all characters and support explicit yes/no decisions.
The source contains two anomalies that must remain visible:

- set `175-1-1`: list and per-person binary annotations disagree;
- set `255-2-0`: one information-accessibility and answerability binary label
  disagrees, so at least one associated list/binary view also disagrees.

Neither is silently corrected.  The primary analysis uses the per-person
information-accessibility binary labels and reports a sensitivity excluding
both anomalous sets.  Answerability is a separate secondary analysis.

## Frozen decision rule

For each accessibility pool, report the cluster-bootstrap 95% interval over
`conv_id` for:

- BeliefQ accuracy;
- complete accessibility-graph accuracy;
- conditional graph-error rate among BeliefQ-correct sets;
- false-attribution and missed-access rates among per-character questions.

The cross-benchmark measurement claim is supported only if the lower 95%
cluster-bootstrap bound of the conditional graph-error rate is above zero in
the 642-set inaccessible pool, both with all sets and after excluding the two
source-anomaly sets.  The 228-set accessible pool is a control and cannot rescue
a failed primary pool.  A 1.5 log-odds belief-margin subset is a preregistered
robustness analysis, not a replacement endpoint.

## Claim boundary

A passing result permits the narrow statement that correct binary first-order
belief choice can coexist with an incorrect information-accessibility graph in
FANToM multi-party conversations.  It does not establish a causal internal
mechanism, human-like theory of mind, model-family generality, or prevalence in
unrestricted natural language.  A null result defines an external boundary of
the synthetic finding and must not be hidden by adding similar checkpoints.
