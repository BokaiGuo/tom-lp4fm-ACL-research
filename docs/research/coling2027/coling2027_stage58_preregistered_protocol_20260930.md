# COLING 2027 Stage 58: Independent Typed-Topology Replication

## Reader question

Do the three directional language-form by typed-conflict interactions reported
on the existing 30-world pool reproduce on independently generated worlds?

## Frozen protocol

- Model: Qwen2.5-7B-Instruct, unchanged local revision and tokenizer.
- Independent units: 40 newly generated latent worlds.
- Independence: zero latent-signature overlap with the Stage 43, Stage 23, and
  Stage 48 source pools.
- Factors: role, object, and joint role-object conflict; 1,024 and 2,048 tokens.
- Prespecified axes and directions:
  - description order: joint-minus-average-single > 0;
  - explicit name versus ambiguous pronoun: joint-minus-average-single < 0;
  - affirmative evidence versus negated exclusion: joint-minus-average-single > 0.
- Scoring: frozen single-token answer-source margin; no free decoding.
- Primary uncertainty: world-clustered 95% bootstrap interval (20,000 draws).
- Robustness: paired directional sign-flip test (100,000 draws), Holm-corrected
  across the three axes, and paired standardized effect size.

## Promotion and stop rules

An axis replicates only if its pooled bootstrap interval is wholly in the
prespecified direction, both context-length point estimates have that direction,
and the Holm-adjusted directional sign-flip p-value is at most 0.05.

- 3/3 axes: report full independent replication in the COLING main text.
- 2/3 axes: report partial replication and center only the two surviving axes.
- 0/3 or 1/3 axes: do not claim stable typed linguistic arbitration; reframe the
  paper around construction- and scenario-conditional diagnostics.

All outcomes are retained. No axis, direction, seed, or threshold may be changed
after scoring begins.
