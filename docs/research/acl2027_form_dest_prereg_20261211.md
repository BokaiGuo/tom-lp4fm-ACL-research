# Form × destination: pre-registered predictions

**Date:** 2026-12-11
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_form_dest_promptset.py`
**Written before any row was scored (the build has run; no model has).**

## Why this cross

The benchmark coverage matrix shows two factors that have never been crossed with the
destination manipulation:

- `syntax_integrity` exists only in the syntax–semantics set, where the destination is
  fixed at `reality`;
- `voice_M` exists in the voice and multifactorial sets, again with the destination fixed.

The destination result — the answer becomes whichever candidate the move sentence names,
with `reality` at exactly 0.000 when it is not named — is the programme's central
behavioural claim. This set asks whether it survives when the naming sentence is
ungrammatical or passive.

## Design

Placement sentence canonical. Move sentence varies on three factors:

| Factor | Levels |
|---|---|
| `syntax` | `canonical` / `scramble` (constituent shuffle, locations kept atomic) / `telegraphic` (function words dropped) |
| `voice_M` | active / passive |
| `dest` | `reality` / `other_agent` |

12 conditions × 120 discovery worlds = 1,440 rows. PM cell only (placement + move), no
access sentence.

**Anchors.** `canonical / active / reality` reproduces the lattice P+M cell byte for byte in
120 of 120 worlds. Every condition's candidate-string counts equal its own destination's
canonical counts — asserted at build.

## Predictions

**P-F1.** The baseline cell reproduces: Qwen2.5-7B 0.150, Llama 0.867, Mistral 0.975,
Phi 1.000, Qwen3-8B 0.508.

**P-F2 (decisive).** `syntax = scramble` keeps the destination capture: for Qwen2.5-7B the
named candidate's win rate is ≥ 0.50 at both destinations, i.e. within 0.10 of `canonical`.
If it fails, the effect requires grammatical structure and the paper's sentence must say so.

**P-F3.** `voice_M` does not change which candidate wins: `p_named` differs by ≤ 0.10
between active and passive at each syntax level.

**P-F4.** `telegraphic` behaves like `canonical` on `p_named` (≤ 0.10), because it keeps word
order and content words and only removes function words.

**P-F5.** Phi-3.5-mini stays at 1.000 in `canonical` and `telegraphic` and is reported as-is
in `scramble`; a drop in `canonical`/`telegraphic` would indicate a construction artefact.

## What each outcome licenses

| Result | Reading |
|---|---|
| Capture survives scramble | The effect is carried by the presence and adjacency of the location strings, not by grammar. This is the strongest form of the claim and it would be demonstrated, not assumed. |
| Capture fails under scramble but survives telegraphic | Word order matters, function words do not: the model needs a readable sequence, not a grammatical sentence. |
| Capture fails under both | Grammar is required; the behavioural statement must be restricted to well-formed records, and the robustness section says so. |

## Relation to the rest of the benchmark

This set is the first row of the expansion matrix: form factors crossed with the
destination manipulation. The next crosses, in order of value, are voice × `dest` at the
FULL cell, difficulty × `rivals`, and syntax × `rivals`.
