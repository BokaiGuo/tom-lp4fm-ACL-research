# Negative-result repair audit (2026-10-11)

This is a research-asset diagnostic; it does not modify the manuscript or submission package.

## What was repaired

- **Mistral formatting gate:** the frozen four-token variant mapped 639/720 rows (88.75%). The 81 failures emit truncated action continuations such as `Nora will look`; a 16-token sensitivity run maps all 720/720. This repairs output coverage, not the frozen preregistered estimate.
- **Qwen interface failure:** explicit typed-choice prompts remove errors on the 120-row controlled probe (40/40 per topology), but neutral/fixed controls retain object-decoy failures. The cause is therefore information-state wording, not a universal reasoning repair.

- **Mistral semantic probe:** after replacing the four-token budget with typed-choice output on four matched object-decoy rows, only 1/4 selects queried belief and 3/4 select reality. Thus the max-16 fix repairs coverage, but not the underlying semantic negative.

- **Mistral explicit-target repair:** on the same four rows, an explicit queried-belief instruction with a 16-token budget yields 4/4 queried-belief outputs. This identifies the earlier 1/4 result as an interface-plus-budget failure; the frozen max-4 result remains unchanged.

- **Mistral option-label sensitivity:** forcing a single A/B/C/D output yields 2/4 queried-belief outputs; two still select reality. The label interface changes coverage/format, but does not remove the semantic negative (n=4).

- **Universal protocol smoke:** the model-agnostic candidate-continuation scorer completed an end-to-end Llama row and exposed a pairwise/full-set hidden failure without decoding generated text (pairwise pass, full-set winner=other_agent).

- **Llama residual audit:** two of the three exact named-prompt residual rows were rescored with the universal protocol; both remain pairwise-pass/full-set-winner=other_agent. This is semantic model behavior, not an output-mapping defect.

- **Llama targeted repair:** on 12 role-decoy/coreference rows, explicitly naming the queried agent yields 9/12 queried-belief outputs; on the 7 rows shared with the typed-choice baseline, this is 5/7 versus 2/7. Three rows still emit OTHER, so the effect is partial and exploratory.

- **Llama named max-16 residual replay:** the three exact residual rows were rerun with a 16-token budget; all three still map to OTHER, including both 1024- and 2048-token contexts. This rules out the named-prompt output budget as the cause of the residual semantic failure.

- **Epistemic-branch protocol repair:** the typed epistemic variant had an unreachable inner dispatch branch and was silently using the neutral wording. The branch is now reachable and the full test suite passes (148 passed, 2 skipped). A corrected 3-row Llama replay shows one budget-only truncation repair (BELIEF at 16 tokens), while two rows remain unresolved (OTHER or multiple candidates).

- **Option-label diagnostic:** forcing A/B/C/D removes the multiple-candidate formatting failure on all three rows, but the mapped decisions are OTHER, REALITY, and BELIEF. Thus formatting can be repaired, while two semantic errors remain.

- **Full-set residual audit:** summed and mean-token candidate-continuation scores agree on all three rows: pairwise pass=3/3, full-set winner OTHER=3/3, hidden failure=3/3. The third row's free-generation BELIEF output is therefore not evidence that its underlying candidate preference was repaired.

- **Candidate-order control:** with a fixed BELIEF/ACTUAL/OTHER/DISTRACTOR order, all three rows output OTHER. The randomized A/B/C/D variation is therefore an interface/order effect around a stable underlying OTHER preference, not a general semantic repair.

- **Tokenization control:** a fixed-option-label full-set scorer on the first residual row also selects OTHER, ruling out candidate-string length/tokenization as the source of the negative result.

- **Phi object-decoy probe:** the completed 12-row typed-choice probe yields 8/12 queried-belief outputs (the remaining four emit reality). The earlier 8/8 smoke was therefore a partial, order-dependent view; typed labels do not repair Phi uniformly.

- **Phi long-context hard slice:** the four 2048-token description-order/negation rows that emitted reality under typed-choice also emit reality under an explicit queried-belief instruction (4/4). The remaining failure is therefore a long-context × language-rewrite semantic interaction, not a label-format defect.

- **Phi option-label control:** forcing A/B/C/D on the same four rows still maps 4/4 to reality, ruling out candidate-text parsing as the cause.

## Remaining status

The CUDA driver is currently unavailable. The Phi object-decoy 12-row probe was completed by resumable CPU replay; the Mistral 120-row typed-choice probe remains queued. Both exploratory probes remain separate from frozen bridge evidence.

## Boundary

The frozen negative directions remain model-dependent findings. Output-budget and typed-label changes improve measurement coverage under controlled interfaces; they do not establish a universal source-routing law, natural-benchmark validity, or cross-dataset generation prediction.
