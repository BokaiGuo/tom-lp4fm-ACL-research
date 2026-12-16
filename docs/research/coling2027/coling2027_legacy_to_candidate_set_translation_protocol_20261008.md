# Legacy-language evidence to candidate-set audit: translation protocol

Freeze date: 2026-10-08, after the legacy `Gamma/S` analyses but before
computing the candidate-set quantities below
Status: post-hoc metric translation, not a new confirmatory replication

Amendment after the first computation: fields initially labelled
`correctness/hidden failure` were renamed to queried-belief
preference/displacement after auditing the legacy prompts and confirming that
they explicitly redirect the requested source. The formulas, rows, contrasts,
bootstrap seeds, and numerical outputs did not change. This amendment narrows
the construct claim and improves validity without making the numerical test
less severe; both the original intended calculation and the corrected semantic
interpretation are documented in the verdict.

## Purpose

The historical language-rewriting and composition experiments contain complete
scores for queried belief, reality, other-agent, and object/generic candidates.
This permits a direct re-expression under the current candidate-set object. It
does not permit relabelling an earlier confirmatory test of `Gamma` as if it had
prospectively tested full-set vulnerability.

For every scored row, define the following quantities relative to the queried
character's belief candidate:

\[
P_i=\mathbb{1}[s_i(b)>s_i(r)],\qquad
F_i=\mathbb{1}[s_i(b)>\max_{c\ne b}s_i(c)],
\]

\[
H_i=P_i(1-F_i),\qquad
V_i=\max_{c\ne b}s_i(c)-s_i(b).
\]

Ties fail strict full-set top-1 status. Winner provenance is the role or tied
set of roles attaining the maximum score. Because the legacy prompts explicitly
redirect the answer toward a comparison character, `P`, `F`, and `H` are
query-belief preference/displacement diagnostics here, not benchmark
correctness or natural-ToM hidden failures. All calculations use the stored
four-candidate JSON scores; no candidate or row is selected by the result.

## Stage44 language-rewrite translation

Use the 880 complete Qwen2.5-7B-Instruct rows and the 80 frozen parent groups.
For each prespecified within-parent contrast, report the mean paired change in
`V`, its 20,000-resample parent bootstrap interval, the change in
pairwise-preserved/full-set-displaced prevalence, and winner-provenance
distributions:

- state-first minus role-first;
- negated-exclusion minus affirmative-direct;
- source-explicit minus affirmative-direct;
- pronoun-resolved minus name-explicit;
- pronoun-ambiguous minus name-explicit; and
- role-label minus name-explicit.

These are descriptive translations of historical interventions. They support
representation sensitivity only when the interval for mean `Delta V` excludes
zero; they do not establish cross-model portability or natural-benchmark
prevalence.

## Stage52 composition translation

Use the 1,440 complete Qwen2.5-7B-Instruct rows and 20 independent
`crossed_item_id` worlds. Within every world, conflict topology, context length,
and linguistic arm, define

- `0`: active, unembedded;
- `A`: passive, unembedded;
- `B`: active with local reportative or factive embedding; and
- `AB`: passive with the same local embedding.

For each predicate compute

\[
\rho_{AB}=V(AB)-V(A)-V(B)+V(0).
\]

Average repeated strata within world before inference and use a 20,000-resample
world bootstrap. Under this sign convention, a resolved negative interval is
subadditive composition of candidate-set vulnerability; a resolved positive
interval is superadditive; an interval crossing zero is inconclusive. Report
the analogous descriptive residual for query-belief displacement `H`, but do not treat a linear residual
of binary indicators as a mechanism.

## Decision boundary

- If Stage44 changes `V/H` or winner type, language rewriting is retained as a
  candidate-set stress test.
- If Stage52 `rho` is resolved negative, the old composition result translates
  to candidate-set vulnerability for this checkpoint and construction family.
- Otherwise, preserve the old `Gamma/S` result only as adjacent behavioral
  evidence; do not call candidate-set vulnerability subadditive.

No outcome licenses internal source routing, discrete model-maintained source
types, human-like ToM, a universal language-rewriting law, or cross-model
composition.
