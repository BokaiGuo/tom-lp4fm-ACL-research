# Stage 76 robust wrong-source world-concentration protocol

## Research question

Stage 75 established positive typed wrong-source capture at a frozen 1.5x odds
margin in seven complete-sequence checkpoint/profile controls. Stage 76 tests the
narrow rival that this result is necessary to only one crossed world per profile.

## Frozen inputs and unit of analysis

- Reuse the seven hash-locked score files and validation logic from Stage 75.
- Retain the Stage 75 primary threshold: wrong-source odds over queried belief
  greater than 1.5x, equivalent to a log-probability margin greater than
  `log(1.5)`.
- A robust event must also satisfy the Stage 75 binary-correct condition:
  queried belief outranks reality.
- The sampling/concentration unit is the crossed world. Each profile contains
  720 rows over 20 worlds. Profiles are analyzed separately.

## Prespecified primary gate

For each named checkpoint/profile, remove each world in turn and recompute the
robust hidden wrong-source rate over the remaining rows. The single-world rival
is excluded for that profile if every leave-one-world-out rate is strictly
positive. Stage 76 passes jointly only if all seven profiles pass this gate.

## Descriptive concentration diagnostics

Report, without additional pass/fail thresholds:

- number and fraction of worlds containing at least one robust event;
- largest single-world share of all robust events;
- inverse-Herfindahl effective number of contributing worlds;
- minimum and maximum leave-one-world-out rate;
- per-world robust-event counts and rates;
- cumulative share of robust events captured by the top-k worlds.

These diagnostics may show concentration even when the primary single-world
rival is excluded. They are not prevalence estimates and will not be pooled
across checkpoint/profile controls.

## Claim boundary and stopping rule

A joint pass permits only: the frozen 1.5x behavioral score-separation result is
not necessary to any single crossed world in the seven named profiles. It does
not establish diffuse support across natural scenarios, population prevalence,
calibrated confidence, independence among profiles, or an internal causal
mechanism. No new model inference is authorized by this protocol. After this
audit, stop expanding the checkpoint list unless a new result could change the
claim tier.

