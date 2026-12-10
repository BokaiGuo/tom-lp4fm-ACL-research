# Source-ablation lattice pilot: is in-context source arbitration additive and local?

**Version:** 2026-11-26, written before any lattice row is scored.
**Status:** exploratory pilot on the discovery split. Not claim-eligible. It
decides whether the source-arbitration reframing is worth a full protocol.

## Question

The one finding that replicated across seven model profiles is the hidden
wrong-source gap: the binary belief-over-reality comparison is right while the
four-candidate winner is another source (other-agent capture on Llama, reality
persistence on Phi). Almost every other manipulation flipped sign across
models (description order, negation, provenance).

Scoring is suffix log-probability with all four candidates mentioned in the
record, so the "candidate set" is the set of **source sentences in the
context**, not an answer menu. The pilot asks how each source sentence moves
each candidate's score:

- **Locality.** A sentence about source j should move candidate j. A sentence
  irrelevant to the queried agent's belief (other-agent directory/report,
  object label/nearby entry) should not move the belief-minus-reality margin.
  Movement of that margin by an irrelevant source is a *spillover*
  (an IIA-type violation of the correct arbitration rule).
- **Additivity.** Whether source effects combine additively on the
  belief-versus-best-rival margin. Only *crossover* interactions (an effect
  with CI-excluded opposite signs at the two levels of another factor) are
  counted, because they survive every monotone rescaling of the score.
- **Profiles.** Whether checkpoints differ in which sources spill over, which
  would be the candidate explanation for the cross-model sign flips.

## Design

Discovery worlds (120; 30 per topology), fluent prose, production wording,
the mainline renderer (`record_lines`, task line, question). The placement
sentence (queried belief) is always present. Binary factors:

| Factor | Sentence |
|---|---|
| `M` | the move sentence (reality) |
| `O` | other-agent source (`a_directory`, or `a_report` in report topologies) |
| `D` | object source (`a_nearby`, or `a_label` in label topologies) |
| `T` | the access tail (`a_tail`: queried agent did not observe the move) |

plus `order` (target sentences first or rival sentences first) whenever `O` or
`D` is present, and one **prior** prompt with no record. That is 29 prompts
per world, 3,480 rows. All four candidates are scored in every prompt with
`joint_prompt_space_candidate_suffix_v2` (raw prompt, no chat template,
microbatch 1). The full cells reproduce the mainline zero-shot prompts; the
builder checks this byte for byte.

Models: `qwen25_7b_instruct` and `llama32_3b_instruct` (the two with the most
contrasting hidden-failure profiles), then the other two panel models if time
allows.

## Quantities (fixed now)

Margin `m = s(QB) - max_{c != QB} s(c)`; belief-reality margin
`d = s(QB) - s(RE)`. Effects are differences of world means between factor
levels, averaged over the other factors (main effects), or within one level
of another factor (simple effects). Factor effects use the 16 `target_first`
cells only (a balanced 2^4 design; cells without a rival exist only in that
order). The order effect is reported separately as rival-first minus
target-first on `m`, over cells with a rival. *(Clarified 2026-11-26 after
scoring started but before any score was read: pooling both orders would
leak the order effect into `O` and `D`.)* CIs: world-cluster bootstrap, 2,000
resamples, seed 20261126.

## Decision rule (fixed now)

Per model:

1. **Spillover:** the main effect of `O` or of `D` on `d` has a 95% CI
   excluding 0.
2. **Crossover:** at least one pair of factors has a simple effect on `m` with
   CIs excluding 0 and of opposite sign at the two levels of the other factor.

Across models:

3. **Profile difference:** for at least one factor, the Qwen-minus-Llama
   difference of its main effect on `d` or `m` has a CI excluding 0.

**Go** if (1 or 2) holds for both models and (3) holds. **Stop** (return to
the existing program) if neither 1 nor 2 holds for either model. Anything else
is reported as mixed and decided after the other two models.

No threshold, factor, or quantity above may be changed after the first scored
row; additions are reported as post hoc.
