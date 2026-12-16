# Accuracy--source identifiability extension verdict

Date: 2026-09-30

## Decision

`binary_accuracy_overstates_typed_source_control_extended_validated`

The original measurement result remains valid, and all three newly added
settings have strictly positive full-sample and tie-excluded world-cluster
bootstrap lower bounds. Binary queried-belief-versus-reality accuracy therefore
conceals cases where the query-specified queried belief loses to another typed
competitor across the tested checkpoint, answer-length, and within-Qwen2.5
scale settings.

## Added settings

| Setting | Binary accuracy (95% CI) | Typed source-control accuracy (95% CI) | Hidden wrong-source rate (95% CI) | Hidden among binary-correct (95% CI) |
|---|---:|---:|---:|---:|
| 7B Base, 40 independent worlds, single token | 86.67% [80.49%, 91.97%] | 78.37% [71.70%, 84.28%] | 8.30% [5.30%, 11.70%] | 9.57% [6.14%, 13.47%] |
| 7B Base, 20 independent worlds, two-token sequence | 89.44% [80.00%, 96.67%] | 80.14% [68.75%, 89.44%] | 9.31% [4.86%, 14.44%] | 10.40% [5.23%, 16.55%] |
| 3B Instruct, 40 independent worlds, single token | 55.00% [43.94%, 66.18%] | 32.73% [23.18%, 42.61%] | 22.27% [15.23%, 30.23%] | 40.50% [29.26%, 52.83%] |

The 3B setting is the strongest measurement warning: a binary score of 55.00%
falls to 32.73% when the other-agent and object-distractor candidates are
included. Among rows counted correct by the binary metric, 40.50% are hidden
wrong-source captures. These values describe the tested answer interface; they
do not identify why the smaller checkpoint behaves differently.

Across the added settings, most hidden captures are other-agent captures:

- independent 7B Base: 214 other-agent, 2 object-distractor, and 3 top ties;
- two-token 7B Base: 66 other-agent and 1 object-distractor;
- independent 3B Instruct: 338 other-agent and 250 object-distractor.

## Four-round analysis review

1. **Calculations.** Binary correctness is `belief > reality`; typed correctness
   is `belief > max(reality, other_agent, object_distractor)`. The identity
   `binary rate - typed rate = hidden wrong-source rate` holds to `1e-12` in all
   seven datasets. Testing a nonnegative incidence against exactly zero would
   be mathematically trivial after observing any capture, so inference uses a
   world-cluster prevalence interval rather than a nominal p-value.
2. **Data handling.** All seven files have exact expected row counts and unique
   IDs, finite scores, four distinct candidate strings, and zero nesting
   violations. Ties remain conservatively incorrect; excluding all tied rows
   leaves every primary and extension lower bound above zero.
3. **Per-table audit.** Seven summary rows, 28 confusion cells, 66 descriptive
   strata, and 14 severe examples were generated. Dataset-level and stratum
   rates have world-cluster uncertainty intervals, and every point estimate is
   contained within its reported interval.
4. **Cross-table audit.** Confusion counts exactly reconstruct every summary
   count and rate. A deterministic rerun reproduced all output hashes.

## Evidence hashes

- extended summary: `009c2c32f6230c11584553329b968dd41737fa9716504af210f0c94cda326a93`
- confusion table: `c2527953a3a1ba19f523e316a65fdfd7b9e601653732d9e088a9d403d1711ed5`
- strata table: `0b284a0e6d5217a6cbefcf0c69f4f03869b597f4080dc9d68da3a8c3dbcc7cf1`
- severe examples: `b9f670c8875828e3135cebf9e8d1baff2a61b2820fda3c68608358fd188c4803`
- decision: `81738ce5118f5f0f75327137deef92d6aec11e47f2acbb1af586277ac032f994`

## Claim boundary

The safe claim is a measurement claim about behavioral answer-interface
arbitration: binary belief-versus-reality accuracy can materially overstate
typed source control. The extension still covers only Qwen2.5 checkpoints. It
does not establish model-family generality, natural-language prevalence,
human-like theory of mind, or an internal causal source-selection mechanism.

