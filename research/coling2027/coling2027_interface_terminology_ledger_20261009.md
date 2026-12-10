# Terminology ledger for candidate scoring and generation interfaces

Date: 2026-10-09
Status: search-grounded terminology decision; no manuscript change.

The targeted search covered multiple-choice/free-form evaluation, answer-format
sensitivity, option-order sensitivity, scoring-method variation, construct
validity, and ToM evaluation. Search records are retained under
`results/coling2027/phi35_generation_bridge_20261009/literature_*.jsonl`.

| Candidate phrase | Intended operational meaning | Closest literature term | Representative source | Relation | Decision | First-use wording |
|---|---|---|---|---|---|---|
| evaluation-interface dependence | Pairwise continuation scoring, full candidate-set argmax, and option-free generation produce different decisions on the same fixed prompt and answers | task-format variation; method-dependent predictions; scoring-method variation | Tsvilodub et al. (2024), *Predictions from language models for multiple-choice tasks are not robust under variation of scoring methods*, arXiv:2403.00998; Wiegreffe et al. (ICLR 2025 Spotlight), *Answer, Assemble, Ace*, arXiv:2407.15018 | same at the broad behavioral level, but our three-interface decomposition is narrower | `descriptive_plain_language` | “We compare decisions across three evaluation interfaces: pairwise scoring, full candidate-set scoring, and option-free generation.” Do not capitalize or present the phrase as a named effect. |
| selection bias | Preference for option identifiers or positions in formatted multiple choice | selection bias; option-order sensitivity | Zheng et al. (ICLR 2024 Spotlight), *Large Language Models Are Not Robust Multiple Choice Selectors*, arXiv:2309.03882; Pezeshkpour and Hruschka (2023), arXiv:2308.11483 | neighboring and narrower | `established_reuse` only for actual option-ID/position effects | The current independent-continuation scores expose no option IDs or option order, so “selection bias” must not name the main result. |
| answer-format sensitivity | Accuracy changes when the expected response form changes | task-format sensitivity / free-form versus multiple-choice evaluation | Chandak et al. (2025 preprint), *Answer Matching Outperforms Multiple Choice for Language Model Evaluation*, arXiv:2507.02856; Wiegreffe et al. (ICLR 2025 Spotlight), arXiv:2407.15018 | neighboring | `established_with_qualifier` | Use “sensitivity to the evaluation interface” and state the exact interfaces; do not imply that grammatical answer formatting alone was manipulated. |
| construct validity | Whether an operational benchmark interface supports the intended inference about model capability or behavior | construct validity / validity of evaluation strategy | Chandak et al. (2025) compare evaluation strategies against human grading and show model rankings change; Tsvilodub et al. (2024) emphasize researcher degrees of freedom under scoring-method variation | broader consequence | `established_reuse` | Candidate-set and generation disagreements are evidence relevant to construct validity, not by themselves a complete validity proof. |
| choice-set effect | A candidate's selection changes when alternatives are added or removed | choice-set/context effects in behavioral decision research; option sensitivity in LLM evaluation | The focused NLP/LLM searches found option-order and selection-bias work, but no authoritative source using “choice-set effect” for the exact independent-continuation object | neighboring | `terminology_unverified` | Do not use as a headline term. Describe the added-candidate contrast directly. |
| candidate-set identifiability | Whether a pairwise preference edge determines the top-ranked answer over a semantically licensed candidate set | no adequate exact term found in the targeted LLM evaluation search; closest work studies multiple-choice scoring robustness and task-format variation | Tsvilodub et al. (2024); Zheng et al. (2024); Wiegreffe et al. (2025) | `no_adequate_match` | `explicit_new_definition` internally; plain definition in paper-facing prose | “We ask whether a pairwise preference identifies the winner of the complete, semantically licensed candidate set.” If the compact label is retained, first use must say “we define.” |

## Naming decision

The new four-model result should not receive a branded name. The defensible
paper-facing description is **decision disagreement across evaluation
interfaces**, followed immediately by the three measured interfaces. “Selection
bias” is too narrow because candidates are scored as independent continuations;
“choice-set effect” is not adequately grounded for this exact construct; and
“construct validity” is the broader scientific consequence rather than the
measured quantity.

## Search boundary

The 2025 answer-matching paper is currently a preprint in the retrieved record.
The ICLR 2024 and ICLR 2025 Spotlight status for the Zheng and Wiegreffe papers
is recorded in their arXiv metadata. Search results are discovery and
terminology evidence; final manuscript citation metadata must still be checked
against authoritative proceedings before submission.

