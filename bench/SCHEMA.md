# Prompt-set benchmark: schema and taxonomy

This directory is the index of every prompt set the programme uses. The sets were built one
at a time as single-factor probes; this is the layer that makes them one benchmark.

## 1. Categories

Every set answers exactly one question. A set is assigned to one category in
`scripts/acl2027_bench.py`.

| Category | Question | Sets |
|---|---|---|
| `arbitration` | Does the model weight sources by the licensed relation? | `lattice`, `mainline_A` |
| `competition` | Which candidate wins, and what makes a candidate compete? | `move_probe`, `noun_overlap`, `candidate_destination`, `position_role` |
| `instruction` | Can an instruction supply the licence mask? | `mask_probe`, `mask_direction` |
| `form` | Does surface form change the answer? | `voice`, `syntax_semantics`, `multifactorial`, `form_dest` |
| `composition` | Are two binary relations composed into a third? | `mainline_B` |
| `cross_task` | Does the same heuristic appear outside the social scenario? | `cross_task` |
| `mechanism` | Which components carry the effect? | ablation / knockout / patching runs |

## 2. Canonical record

Any set that scores candidates must be readable as this shape. Sets that predate the schema
carry the same fields under the listed aliases; `scripts/acl2027_bench.py` records the keys
each set actually has so the mapping is checkable rather than assumed.

| Field | Type | Meaning | Aliases seen |
|---|---|---|---|
| `row_id` | str | unique within a set | — |
| `world_id` | str | the vignette the row belongs to | — |
| `split` | str | `discovery` / `validation` / `locked_test` | — |
| `prompt` | str | the exact text sent to the model, no chat template | — |
| `prompt_sha256` | str | digest of `prompt` | — |
| `candidate_answers` | {role: str} | the four licensed strings, byte-identical across every condition of a world | `options` in the cross-task arm |
| `factors` | {str: str} | set-specific labels; every manipulation is a named field on the row | columns of the bank (`bank_type`, `cell`, `condition`, …) |

Additional fields in specific sets: `condition`, `cell`, `tail`, `dest_role`, `voice_*`,
`difficulty`, `syntax`, `rivals`, `order`, `access`, `task`, `k`, `c_sep`, `target_role`.

## 3. Invariants

These hold across every set and are asserted at build time by the builder of each set.

1. **Candidate identity.** The four candidate strings are byte-identical across conditions
   that render the same world. Any manipulation of the record never edits a candidate.
2. **Equal candidate length.** Within a world the four candidates have the same token count
   under every panel tokenizer (`joint_boundary_equal_length`). This is what makes a
   sum-of-log-probabilities read-out without length normalisation valid.
3. **Anchor.** Every set that includes a lattice-equivalent condition reproduces the
   corresponding lattice prompt byte for byte. The registry records the anchor count.
4. **No locked test.** No builder writes `locked_test` rows and no exploratory scorer reads
   them.
5. **One pre-registration per set.** The registry records the path; `check` reports any set
   without one.

## 4. Coverage

`python3 scripts/acl2027_bench.py coverage` prints a factor × set matrix. Two diagnostics
matter:

- **uncovered factors** — a factor no set manipulates. Currently none.
- **single-set factors** — factors that exist in exactly one set and have therefore never
  been crossed with another. These are where the expansion goes.

At the time of writing the single-set factors include `syntax_integrity`,
`content_presence`, `difficulty`, `voice_O`, `voice_T`, `candidatehood`,
`head_noun_overlap`, `instruction_polarity`, `dest_kind`.

## 5. Expansion

`form_dest` is the first expansion: syntax × voice × destination, which crosses the two
single-set form factors with the programme's central manipulation. The queued expansions, in
order of value:

| Priority | Expansion | Fills |
|---|---|---|
| 1 | `form_dest` (built) | `syntax_integrity` × `dest_role`, `voice_M` × `dest_role` |
| 2 | `difficulty × rivals` | `difficulty` × `rivals` — does an elaborate move sentence compose with a second rival? |
| 3 | `syntax × rivals` | `syntax_integrity` × `rivals` |
| 4 | `voice_T × dest` | the access sentence's construction against a competing destination |
| 5 | `candidatehood × instruction_polarity` | does an instruction work on a non-candidate phrase? |

## 6. Adding a set

1. Write the builder with an anchor assertion and the invariants above.
2. Write the pre-registration before scoring.
3. Add one entry to `SETS` in `scripts/acl2027_bench.py`.
4. Run `index` then `check`; a set with a missing pre-registration or a row-count mismatch
   is reported as a problem and should not be scored until resolved.
