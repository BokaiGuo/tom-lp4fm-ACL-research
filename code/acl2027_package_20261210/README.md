# ACL 2027 source-arbitration package

**Build date:** 2026-12-10
**Status of everything in here:** exploratory (`real_data_exploratory_pilot`), `claim_eligible: false`.
No result in this package comes from a frozen, externally timestamped run.

This package contains the code for the whole experimental program, the pre-registrations,
the measured results, and the proposed follow-up. It is self-contained except for model
weights and the generated corpora/banks, which are produced by the builders below.

---

## 1. What the program tests

Frozen instruction-tuned checkpoints answer a belief question over a four-candidate
licensed answer set. The record states where the object was placed, that it was moved, and
whether the queried agent observed the move. The licensed answer is the queried agent's
belief; the model must weigh sources by that relation.

Measured so far (five checkpoints): models extract every source correctly and then fail to
weight them correctly; the failure is driven by a competing mentioned location; its size
is a property of the checkpoint; and two natural formalizations (a scalar policy-separation
coverage, and binary-to-ternary composition) fail across the panel.

## 2. Model panel

The five checkpoints already scored are in `manifests/panel_extended.json` (one entry) plus
the four frozen entries described in `docs/research/acl2027_behavioral_mainline_protocol_20261122.md`.

For a full run, acquire and pin **the latest revision available at download time** for:

| Role | Model family | Params | bf16 weights | Minimum hardware |
|---|---|---|---|---|
| Anchor, current gen | Qwen3 | 8B | ~16 GB | 1× 24 GB GPU |
| Anchor, scale | Qwen3 | 14B | ~28 GB | 1× 40 GB or 2× 24 GB |
| Anchor, scale | Qwen3 | 32B | ~64 GB | 2× 40 GB |
| Cross-family | Llama 3.1 / 3.3 (or newer) | 8B / 70B | 16 / 140 GB | 1× 24 GB / 4× 40 GB |
| Cross-family | Gemma 3 | 12B / 27B | 24 / 54 GB | 1× 40 GB / 2× 40 GB |
| Cross-family | Mistral Small | 24B | ~48 GB | 2× 24 GB |
| Cross-family | Phi-4 | 14B | ~28 GB | 1× 40 GB |
| Training-stage panel (optional) | OLMo 2 base / SFT / DPO / instruct | 7B / 13B | 14 / 26 GB | 1× 24 GB |

Notes that matter for validity:

- **Pin the revision hash**, do not use a moving tag. Record it in the panel entry exactly
  as `run_acl2027_behavioral_mainline_scoring.panel_entry` expects.
- **One generation per family is not a scale test.** Qwen3-8B vs Qwen2.5-7B confounds
  training generation with a 1B size change; report it as a generation comparison only.
- All checkpoints must be **non-quantized bf16**; the runner refuses anything else.
- The panel above reflects what was available as of mid-2026. Newer releases may exist;
  the requirement is "latest at acquisition", recorded by hash.

## 3. Environment

Tested with: Python 3.12, `torch 2.8.0+cu128`, `transformers 4.57.0`, `accelerate`,
`numpy`, `scipy`. Single 16 GB GPU was enough only for ≤ 8B with CPU offload
(`gpu_memory_fraction` 0.85–0.88); loading is slow but correct.

```bash
pip install torch transformers accelerate numpy scipy
```

## 4. Reproduction order

All commands run from the repository root. `scripts/` must stay importable as a package
(`scripts/__init__.py` is included).

### 4.1 Corpus and banks (CPU only)

```bash
python scripts/build_acl2027_fresh_controlled_corpus.py          # 360 worlds, 120/60/180
python scripts/build_acl2027_behavioral_mainline_banks.py        # Experiment A, 17,112 rows
python scripts/build_acl2027_behavioral_mainline_experiment_b.py # Experiment B, 25,920 rows
python scripts/analyze_acl2027_behavioral_mainline_gates.py --help
```

Banks record per-tokenizer metadata. A checkpoint added after the bank was built has no
entry; `scripts/augment_acl2027_bank_tokenizer.py` adds one for rows whose demonstration
texts are reconstructable, and `scripts/acl2027_mainline_exploratory_score.py` falls back
to a lenient invariant check for the rest. **Rebuilding the bank with an extra tokenizer
changes the irrelevant-control prompts** (the token-matched filler is chosen across all
panel tokenizers) — do not do it, it breaks cross-model comparability.

### 4.2 Arbiter and per-cell decomposition (GPU)

```bash
python scripts/acl2027_source_lattice_pilot.py build
python scripts/acl2027_source_lattice_pilot.py build-oracle
python scripts/acl2027_source_lattice_pilot.py score --model-analysis-id <id> --split discovery
python scripts/acl2027_source_lattice_pilot.py analyze
```

### 4.3 Probe suite (GPU, small)

```bash
python scripts/acl2027_move_probe.py build
python scripts/acl2027_move_probe.py score   --model-analysis-id <id>
python scripts/acl2027_move_probe.py analyze --models <ids...>

python scripts/acl2027_mask_probe.py build
python scripts/acl2027_mask_probe.py score   --model-analysis-id <id>
python scripts/acl2027_mask_probe.py analyze --models <ids...>

python scripts/acl2027_mask_direction_probe.py build
python scripts/acl2027_mask_direction_probe.py score <id>
python scripts/acl2027_mask_direction_probe.py analyze <ids...>

python scripts/acl2027_noun_overlap_probe.py build
python scripts/acl2027_noun_overlap_probe.py score   --model-analysis-id <id>
python scripts/acl2027_noun_overlap_probe.py analyze --models <ids...>
```

Each probe asserts at build time that its baseline condition reproduces the lattice cell
byte for byte; a build that fails that assertion refuses to write.

### 4.4 Mainline gates (GPU)

```bash
# exploratory path: discovery + validation only, refuses locked_test
python scripts/acl2027_mainline_exploratory_score.py \
  --model-analysis-id <id> --bank <experiment_a_banks.jsonl> \
  --output-dir <out> --splits discovery validation

python scripts/analyze_acl2027_behavioral_mainline_gates.py \
  --experiment A --bank <bank> --scores <out>/scores.jsonl --output <out>/gates.json \
  --evaluation-split validation --surface-tokenizer <id>
```

The **frozen** runner `run_acl2027_behavioral_mainline_scoring.py` refuses full scoring
without an externally timestamped authorization naming the freeze bundle hash. That gate is
deliberate and must not be satisfied with a hand-written file. Its `--engineering-smoke`
mode is the only unauthenticated path, and it is discovery-only by construction.

### 4.5 Cross-task arm (GPU, generation-based)

```bash
python scripts/acl2027_crosstask_v2.py --tasks icl knowconflict multihop rag rare_correct
```

### 4.6 Mechanism attempts (GPU, all failed their controls — kept for provenance)

```bash
python scripts/acl2027_span_ablation.py
python scripts/acl2027_attention_knockout.py
python scripts/acl2027_patch_direction.py
```

## 5. What is in `docs/research/`

| File | Contents |
|---|---|
| `acl2027_behavioral_mainline_protocol_20261122.md` | the pre-registered mainline protocol (A/B/C gates, R1–R5) |
| `acl2027_source_lattice_pilot_protocol_20261126.md` / `_verdict_` | arbitration design and result, P1–P5 |
| `acl2027_percell_decomposition_20261127.md` | the per-cell table, the strongest positive result |
| `acl2027_move_probe_prereg_20261127.md` | move-sentence probe, pre-registration + result |
| `acl2027_mask_probe_prereg_20261209.md` | one-sided instruction probe |
| `acl2027_mask_direction_prereg_20261209.md` | two-sided instruction probe; refutes the four frozen models, holds for Qwen3-8B |
| `acl2027_noun_overlap_prereg_20261210.md` | the pending decisive test: candidate-hood vs lexical overlap |
| `acl2027_mainline_gate_a_and_mask_results_20261209.md` | A1/A2/C1 across five models, plus mask results |
| `acl2027_mainline_gate_b_results_20261209.md` | B1 across five models; two failure modes |
| `acl2027_csep_failure_hypotheses_20261210.md` | literature survey and replacement hypothesis |
| `acl2027_evidence_state_20261209.md` | one-page ledger: established / refuted / open |
| `acl2027_paper_path_decision_20261209.md` | what the paper is, given the failures |
| `acl2027_results_section_20261208.md` | submission-shaped results section for the arbitration line |

## 6. Integrity rules this package assumes

1. Inference only on frozen checkpoints. No pretraining, SFT, LoRA, weight editing, or
   optimizer steps.
2. Model outputs are never treated as human annotation.
3. The locked test is opened once, after the freeze; nothing here opens it.
4. Freeze and execution authorization must be genuinely external. Do not fabricate them.
5. Report per checkpoint; do not pool models.

## 7. Known limitations to state in any write-up

- All measured checkpoints are ≤ 8B and English-only (Qwen3-8B is the only post-2025 model).
- The ToM arm scores suffix log-probabilities; the cross-task arm generates. The two are
  not directly comparable.
- The mechanism question is open: three interventions each failed a selectivity control.
- The move probe's non-candidate control differs in head noun as well as candidate-hood;
  `acl2027_noun_overlap_probe.py` exists to settle exactly that and its results are not yet
  in this package.
