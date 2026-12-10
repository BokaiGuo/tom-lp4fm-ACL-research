# Figure 1 visual-target prompt

Use case: scientific-educational

Asset type: visual target mockup for a reproducible manuscript figure, not final evidence

Paper context: NLP evaluation paper showing that binary false-belief accuracy can mark an answer correct even when another provenance-typed candidate is the model's highest-ranked answer.

Figure ID: Figure 1

Core conclusion: Binary false-belief accuracy does not identify the winning answer source.

Evidence represented: one frozen synthetic world, its four typed candidate answers, one observed qualitative source relation, and the controlled-rewrite design.

Real data anchors:

- Source: `stage58_crossed_pressure_source.jsonl`, world `stage58-crossed-00000`.
- Events: Noah puts shell in CASE; Noah leaves; Sophia moves shell to CLOSET; Sophia tells Ethan VASE; LOCKER is unrelated.
- Query: Where will Noah look for the shell?
- Candidates: CASE / queried belief; CLOSET / reality; VASE / other agent; LOCKER / object-linked distractor.
- Observed partial relation: VASE is the winning source and CASE outranks CLOSET. No complete four-candidate rank and no probabilities are anchored.
- Controlled replay: role-first and state-first wording hold world, query, and candidates fixed; effect direction varies across profiles.

Panel layout: a single left-to-right narrative across A–C occupying about 70% of the area, followed by a full-width D replay strip occupying about 30%.

Panel A: a four-step event timeline with simple line icons and direct state labels.

Panel B: the question as the visual focus, followed by four compact answer chips whose provenance is directly labeled.

Panel C: the hero reversal. A narrow conventional lens shows CASE > CLOSET and binary correct. A larger typed lens shows VASE as winner while CASE > CLOSET, producing a queried-source failure. State the takeaway once in red.

Panel D: two frozen language rows, role-first and state-first. Lock icons mark the same events, query, and candidates. Yellow highlights mark construction order only. Four colored source markers indicate that competition can shift, with a direct label that direction varies by profile.

Visual style: ACL/EMNLP flat vector information graphic; compact manuscript typography; high whitespace; no dashboard panels.

Color system: queried belief blue `#0072B2`; reality teal `#009E73`; other agent orange `#E69F00`; distractor gray `#7B8790`; red `#C43C35` only for the pass/fail reversal.

Constraints: do not invent probabilities, scores, p-values, total ranks, model-family generalizations, or internal-mechanism claims. Omit aggregate statistics, heatmaps, forest plots, and composition residuals.

Output goal: high-resolution visual target for deterministic PDF/SVG/PNG reproduction.

Implementation note: image generation was skipped because the user supplied a precise narrative blueprint and code-native vector drawing gives better control over scientific text, partial ordering, and exact export.

