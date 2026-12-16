# Qwen2.5-3B-Instruct scale-replication verdict

Date: 2026-09-30

## Decision

`stage62_qwen25_3b_scale_replication_partial`

The smaller checkpoint replicated one of the two frozen central axes. The
description-order effect transported to Qwen2.5-3B-Instruct, whereas the
negation/evidential-wording effect did not. Reference form remained descriptive
and centered near zero.

| Axis | 3B Gamma | 95% world-bootstrap CI | Length means (1,024 / 2,048) | Role | Gate |
|---|---:|---:|---:|---|---|
| Description order | +2.3896 | [1.7253, 3.0552] | +3.6065 / +1.1728 | confirmatory | pass |
| Reference form | +0.0584 | [-0.1240, 0.2397] | +0.1299 / -0.0131 | descriptive | no gate |
| Negation/evidence | +0.0629 | [-0.1680, 0.2834] | -0.1923 / +0.3180 | confirmatory | fail |

For description order, the Holm-adjusted directional sign-flip p-value was
0.000020. For negation/evidence it was 0.2990, and the two context lengths had
opposite signs.

## Exploratory paired attenuation

The exact-world 7B-minus-3B comparison was added after the 3B outcome was known,
so it is descriptive and cannot affect the frozen replication tier.

| Axis | Mean Gamma(7B) - Gamma(3B) | 95% paired-world bootstrap CI |
|---|---:|---:|
| Description order | +4.8678 | [3.5149, 6.2938] |
| Reference form | -0.3679 | [-1.0179, 0.2915] |
| Negation/evidence | +3.9537 | [3.3504, 4.5690] |

## Evidence integrity

- 2,640 scored rows and 2,640 unique stimulus IDs
- 240 complete parent groups over 40 independent worlds
- exact stimulus-ID and prompt-hash pairing with the 7B reference
- zero non-finite scored values
- all candidate answers exactly one token under the 3B tokenizer
- deterministic audit rerun with identical matrix, paired-summary, and decision
  hashes

SHA-256:

- score CSV: `a3449f36ab23ee6da4e1c0ecebbc6b4fcba72e7e18d6be4f8ad1b95264c281ae`
- topology matrix: `db0a6e1231933bb2d32a7dec7220bd350033fcbb1858021ee0cc0ecf28fc9264`
- paired descriptive table: `741f5bbf3eb9cadf5e27990174f73696ccd9c09422abeacb1082258ff27807cc`
- decision: `c28f338ca689909d0dd32e1d79ac805510f8874330bc746114354efce1838d5e`

## Claim boundary

The safe extension is that description order changes the query-specified
queried-belief-versus-strongest-typed-competitor geometry at both tested
Qwen2.5-Instruct scales. Negation/evidence is not scale-stable in this test and
must remain specific to the tested 7B checkpoint comparisons. This result does
not establish model-family transfer, a causal capacity effect, or an internal
causal source-selection mechanism.

