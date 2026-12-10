# COLING lexical answer-token prior audit

Date: 2026-09-30

## Verdict

The binary-correct/typed-wrong source-identifiability gap remains positive after
a leave-one-world-out additive answer-token diagnostic in all four tested
Instruct checkpoints. This is a post-hoc robustness result, not a causal
correction and not evidence that all lexical confounds have been removed.

| Checkpoint | Raw hidden gap | Adjusted hidden gap | Adjusted 95% world-bootstrap CI |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 6.74% | 6.10% | [4.28%, 8.14%] |
| Qwen2.5-3B-Instruct | 22.27% | 24.28% | [17.84%, 31.40%] |
| Qwen3-0.6B | 25.08% | 20.04% | [14.66%, 25.80%] |
| Llama-3.2-3B-Instruct | 27.84% | 29.92% | [24.66%, 35.38%] |

For every checkpoint, the bootstrap interval for adjusted minus raw gap crosses
zero. The data therefore support persistence of the gap after the diagnostic;
they do not support a claim that debiasing significantly increases or decreases
its magnitude.

## Diagnostic

For each held-out crossed world, the audit fits centered candidate log
probability as an additive function of typed role and lexical answer token on
the other 39 worlds. It subtracts only the fitted token component, then
recomputes binary belief-versus-reality correctness, four-way typed correctness,
and their hidden wrong-source gap. Inference resamples whole worlds.

The eight answer tokens have large model-dependent effects. Across the
leave-one-world-out folds, mean centered token effects range approximately from
-1.37 to +1.57 log-probability units for Qwen2.5-7B-Instruct, -0.77 to +1.48 for
Qwen2.5-3B-Instruct, -1.98 to +2.17 for Qwen3-0.6B, and -1.31 to +1.24 for
Llama-3.2-3B-Instruct. The reviewer concern is therefore empirically real, not
negligible.

## Design boundary

Token-by-role assignment is not balanced: individual token-role cells occur in
one to eight of the 40 worlds. The additive design remains full rank, with
leave-one-world-out condition numbers from 10.46 to 10.89, but it is not an
orthogonal lexical manipulation. Role-token interactions, contextual lexical
effects, and unmeasured surface-form confounds can remain.

Allowed claim: the typed-source measurement gap remains positive after this
specific leave-one-world-out additive global token-prior diagnostic in the four
tested Instruct checkpoints.

Forbidden claims: all lexical confounds have been eliminated; the adjustment
causally identifies source control; the result generalizes beyond the frozen
candidate interface, tested worlds, or tested checkpoints.

## Artifacts

- `results/coling2027/lexical_prior_debias_20260930/lexical_debias_summary.csv`
- `results/coling2027/lexical_prior_debias_20260930/lexical_token_effect_summary.csv`
- `results/coling2027/lexical_prior_debias_20260930/token_role_balance.csv`
- `results/coling2027/lexical_prior_debias_20260930/lexical_prior_debias_decision.json`
- `results/coling2027/lexical_prior_debias_20260930/raw_vs_lexical_debiased_gap.pdf`
- `results/coling2027/lexical_prior_debias_20260930/lexical_token_effect_ranges.pdf`

No manuscript source or submission package was modified.
