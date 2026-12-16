# Qwen3-0.6B generation/scale-boundary verdict

Date: 2026-09-30

## Decision

`stage63_qwen3_06b_description_order_validated`

The frozen description-order gate passed on the exact 40 independent Stage 58
worlds. The two diagnostic axes did not preserve the Qwen2.5-7B geometry:
reference form and negation/evidential wording were both negative at
Qwen3-0.6B.

| Axis | Qwen3-0.6B Gamma | 95% world-bootstrap CI | Length means (1,024 / 2,048) | Role | Result |
|---|---:|---:|---:|---|---|
| Description order | +0.6756 | [+0.3436, +1.0374] | +0.0655 / +1.2857 | confirmatory | pass |
| Reference form | -1.6887 | [-2.0459, -1.3178] | -1.7931 / -1.5843 | descriptive | negative diagnostic |
| Negation/evidence | -0.6605 | [-0.9497, -0.3817] | -1.1284 / -0.1926 | boundary diagnostic | reverses legacy 7B direction |

For description order, the directional world sign-flip p-value was 0.000080.
Both length means were positive, as required by the frozen gate. The separate
1,024-token interval crossed zero; the protocol did not require each
length-specific interval to exclude zero.

Description order is therefore the only tested axis currently positive across
Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct, and Qwen3-0.6B. This is a bounded
checkpoint result, not a model-family law.

## Post-hoc exact-world contrasts

These comparisons were added after the Qwen3 outcome and are descriptive only.

| Comparator minus Qwen3-0.6B | Axis | Mean Gamma difference | 95% paired-world bootstrap CI |
|---|---|---:|---:|
| Qwen2.5-7B-Instruct | Description order | +6.5818 | [+5.5514, +7.5983] |
| Qwen2.5-7B-Instruct | Reference form | +1.3792 | [+0.7004, +2.0905] |
| Qwen2.5-7B-Instruct | Negation/evidence | +4.6771 | [+3.9565, +5.3776] |
| Qwen2.5-3B-Instruct | Description order | +1.7140 | [+0.9027, +2.4803] |
| Qwen2.5-3B-Instruct | Reference form | +1.7471 | [+1.3358, +2.1599] |
| Qwen2.5-3B-Instruct | Negation/evidence | +0.7234 | [+0.3634, +1.0515] |

The contrasts quantify attenuation and reversal but cannot isolate model
generation from parameter count.

## Post-hoc source-identifiability diagnostic

On the same 2,640 Qwen3 rows:

- binary queried-belief-over-reality accuracy: 43.37%, 95% world-cluster CI
  [31.40%, 55.38%];
- typed source-control accuracy: 18.30%, CI [11.86%, 25.49%];
- hidden wrong-source capture: 25.08%, CI [15.72%, 35.27%];
- hidden capture among binary-correct rows: 57.82%, CI [43.52%, 70.31%].

There were 450 other-agent captures, 210 object-distractor captures, and 2 top
ties among hidden failures. Excluding all tied rows left the hidden-capture
interval strictly above zero: [15.54%, 34.82%].

## Integrity

- 2,640 scored rows, 2,640 unique stimulus IDs, 240 parents, and 40 worlds;
- exact stimulus-ID and prompt-hash pairing with the 7B reference;
- zero non-finite scored values and zero non-single-token candidate values;
- deterministic rerun reproduced every audit hash.

SHA-256:

- score CSV: `9733e05b8bdf80a6b1f2329b8617bf856a8e38bdcca3914f10d08b24da6c10d7`
- topology matrix: `bdd0c79281c431e2f08301ae5d2f85133dc22f41a5720aeea35c8e6bc905a6d0`
- paired descriptive table: `55c964042e98a6536e6249c2092de49e9428be2e109b0c7ec7268d688956d115`
- source diagnostic: `0afa48b8672e2defddbf05ce834896e41fc4be18f29332c35a020f218db2ff14`
- decision: `ef7aff4658cbece9c95099e1120eb443f7d88db2a3697150b2e657813531b20f`

## Claim boundary

The safe result is that description order continues to alter the behavioral
query-specified queried-belief-versus-strongest-typed-competitor geometry in
the tested Qwen3-0.6B checkpoint. Reference-form and negation/evidence geometry
is checkpoint-sensitive and must not be presented as universal. The experiment
does not establish Qwen3-wide or cross-family generality, isolate generation
from scale, or identify an internal causal source-selection mechanism.

