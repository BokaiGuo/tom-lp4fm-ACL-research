# COLING 2027 multi-token robustness protocol

This protocol is frozen before sequence scoring. It uses the first 20 sorted
world IDs from the independent typed-conflict replication, preserving all
three topologies, both context lengths, and the frozen arm pairs for description
order, reference form, and negation/evidential wording.

Each one-token location label is replaced consistently throughout a world by a
two-token location phrase. The mapping is lexical and fixed across source types,
so no phrase encodes queried belief, reality, other agent, or distractor. All
four candidates must tokenize to exactly two tokens under the focal tokenizer,
remain distinct, and the rebuilt prompt must hit 1,024 or 2,048 tokens exactly.

Candidates are scored by the summed autoregressive log probability of the full
two-token sequence. Equal token counts make sum and mean scoring rank-equivalent.
The answer-source margin and topology interaction are otherwise unchanged.

The directions are frozen from the original experiment. Robustness of the
narrowed central claim requires description order and negation/evidential
wording to have directional 95% scenario-bootstrap intervals, Holm-adjusted
directional sign-flip p-values below .05, and the same direction at both context
lengths. Reference form is reported but is not required, because it failed the
40-world independent replication. Use 20,000 bootstrap draws, 100,000 sign
flips, and Holm correction across all three reported axes.
