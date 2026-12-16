# Natural ToM benchmark source audit for candidate-set intervention

Audit date: 2026-10-08
Status: primary-source audit; no manuscript or submission-package changes
Decision: **select OpenToM as the second natural data source, but treat the
provenance-bearing and matched-generic candidates as a new, preregistered human
annotation layer rather than as original benchmark labels.**

## Audit question and evidence boundary

The intended intervention needs four mutually distinct candidate roles for a
first-order belief query:

1. the queried character's belief;
2. reality;
3. a semantically plausible value borne by another information source; and
4. a length/frequency/mention-matched generic plausible distractor.

This audit asks which source can supply those roles without silently converting
inference or newly written material into official gold annotations. Only the
introducing paper, its official project page, the author-maintained repository,
and files downloaded from that repository are used as affirmative evidence.
Later papers are used only to establish what their own extensions add. Search
snippets, third-party dataset mirrors, and downstream loaders are not treated as
evidence of source fields or licensing.

The labels below are strict:

- **Direct**: the original release contains a field or QA gold answer that
  determines the role for the same story.
- **Derivable from official state**: the author-released generator/state tracker
  deterministically yields it, but it is not an independently annotated field.
- **New annotation required**: a researcher must choose, write, or judge it.
- **Unavailable for this design**: the source does not provide a distinct value
  with the required semantic role.

The presence of an agent, sentence, container, or perception label is not by
itself evidence that its text is a valid answer candidate.

## Executive decision matrix

| Source | Independent unit for inference | Queried belief | Reality | Distinct other-source candidate | Matched generic candidate | Release/licence status | Decision |
|---|---:|---|---|---|---|---|---|
| **OpenToM** | 596 normal story IDs; 343 have `observed=false` | **Direct** from observer `location_fg_fo` gold answer | **Direct** from narrator answer; metadata `new_location` has two non-exact string variants | **Unavailable in original labels**: mover's answer tracks the moved-to/reality value rather than a third value | **New annotation required** | Official GitHub and HF release; CC BY-NC 4.0 | **Primary choice** |
| **ToMi** | 999 unique contexts in each public balanced split; 333 first-order false-belief contexts in test | **Direct** in first-order search QA; also derivable from `Oracle.direct_beliefs` | **Direct** in `reality` QA; also derivable from world state | **Unavailable in original labels**: the two-container world has only belief/reality values; third agent is not a third answer source | **New annotation required** | Official archived GitHub release; CC BY-NC 4.0 | Procedural fallback, not preferred natural source |
| **BigToM** | 200 populated causal templates; 25 conditions/template (5,000 items are not 5,000 independent stories) | Direct for the released belief condition according to the paper | Causal event/state supplies the contrasting world value | No official evidence of a third mutually distinct source-valued answer | New annotation required | Paper states MIT release on official project page; live data artifact not retrieved in this audit | Conditional backup only |
| **Percept-ToMi** | 600 sampled story-question contexts (300 true, 300 false) | Inherited from Fixed and Disambiguated ToMi | Inherited from ToMi | Perceiver lists identify who saw each scene, but do not create a third answer value | New annotation required | Paper describes the data; an official downloadable artifact was not verified here | Useful annotation precedent, not a new source |
| **Percept-FANToM** | 879 retained FANToM contexts (340 true, 539 false) | Inherited from FANToM | Inherited from FANToM | Utterance-audience annotations identify access, not a new candidate value | New annotation required | Paper describes the extension; official artifact not verified here | Exclude as second source: not independent of FANToM |
| **CCoToM** | None: method evaluated on BigToM and FANToM | Inherited | Inherited | None added | None added | Official code repository exists; no repository licence detected by GitHub metadata | Exclude: method, not a data source |
| **PDDL-Mind** | None: method evaluated on MMToM-QA, MuMA, and FANToM | Inherited | Inherited | Explicit state tracking does not add a candidate set | None added | arXiv paper/source verified; no data release used here | Exclude: method, not a data source |

No audited source directly supplies all four candidate roles. The defensible
design is therefore an **annotated intervention on a benchmark**, not a claim
that an existing benchmark already contains a four-way provenance audit.

## 1. OpenToM: recommended source

### Official sources and reproducible snapshot

- Paper: Xu et al., *OpenToM: A Comprehensive Benchmark for Evaluating
  Theory-of-Mind Reasoning Capabilities of Large Language Models*, ACL 2024:
  <https://aclanthology.org/2024.acl-long.466/> and
  <https://arxiv.org/abs/2402.06044>.
- Official project page: <https://seacowx.github.io/projects/opentom/OpenToM.html>.
- Official repository: <https://github.com/seacowx/OpenToM>.
- Official dataset page linked by the project page:
  <https://huggingface.co/datasets/SeacowX/OpenToM>.
- Audited GitHub `main` root-tree object:
  `3f22b66276b2d7ca5fe573c28c79cc0d077aafc5` (a tree SHA, not represented
  here as a commit SHA).
- Relevant official files:
  [`meta_data.json`](https://github.com/seacowx/OpenToM/blob/main/data/opentom_data/meta_data.json),
  [`location_fg_fo_new.json`](https://github.com/seacowx/OpenToM/blob/main/data/opentom_data/location_fg_fo_new.json),
  and [`LICENSE`](https://github.com/seacowx/OpenToM/blob/main/LICENSE).

The workspace snapshot in `external/opentom-official/` preserves the locally
audited raw files, whose SHA-256 values are
`db3a568059c665fcf924f67af00d77bcce8a6a587b034fa0476b954a66e259c8`
(`meta_data.json`) and
`957b153a8dd55aa1495a82bda59397004bbf83c87c1039bd917ee6d02f7f29c2`
(`location_fg_fo_new.json`).

### What the original data directly contains

`meta_data.json` has 596 normal-length story IDs. Each value contains:

- `plot` and `narrative`;
- `plot_info.mover`, `plot_info.observer`, `plot_info.eoi`,
  `plot_info.original_place`, and `plot_info.move_to_place`;
- `new_location`;
- `observed`, recording whether the observer witnessed the mover's action;
- preference, personality, intention, and sentiment fields.

`location_fg_fo_new.json` has the same 596 IDs, each with four fine-location
questions: narrator-final, narrator-initial, mover-final, and observer-final.
Direct inspection gives:

- 343/596 stories with `observed=false`;
- all 343 have a non-missing observer-final gold answer, exactly equal to the
  official `original_place` string;
- in all 343, the observer answer differs from the narrator-final answer;
- narrator-final and `new_location` agree exactly in 341/343 stories. Story
  `71136438` contains the official metadata typo `dinint` where the narrator QA
  says `dining`, and story `71306900` differs only by the article `a`. These two
  rows require explicit human review rather than silent normalization;
- in all 343, `new_location` differs from `original_place`.

Thus these 343 IDs directly provide a clean false-belief pair:

```text
queried belief = observer-final fine-location gold answer
reality        = narrator-final gold answer
```

The normal story ID—not each of its 23 questions—is the statistical unit. The
100 OpenToM-L narratives must not be added as 100 independent stories: the paper
states that they were generated from 100 sampled existing OpenToM plots. They
can support a paired length robustness analysis, not sample-size expansion.

### What OpenToM does *not* directly contain

OpenToM has two protagonists. In all 343 eligible false-belief stories, the
mover-final gold answer is the moved-to value; it matches the narrator answer
exactly in 341 stories and has the same two official spelling/article variants
described above. A mover-labelled answer is therefore not a third mutually distinct
provenance candidate. `personality`, `preferences`, and `intention` are not
location answers. Other place names occurring in prose are not official
candidate labels and can be at a different granularity (room versus container).

Consequently:

- a **distinct other-source location** is not an original gold field;
- a **generic plausible location** is not an original gold field;
- the provenance of either new candidate, its plausibility, and preservation of
  the original question meaning all require new annotation.

### Licence and download status

The dataset repository README and root `LICENSE` specify **Creative Commons
Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**. The CC BY-SA
notice in the project-page footer applies to the website template, not the
dataset; it must not be substituted for the repository licence. The data were
downloadable from the official GitHub raw endpoints during this audit.

### Why it is the first choice

OpenToM is the best trade-off between narrative naturalness and auditable state:

- its narratives are longer and less template-exposed than ToMi;
- it provides explicit mover/observer roles, witness status, old location, new
  location, and aligned fine-location gold questions;
- it yields 343 prospective false-belief story units without relabelling the
  queried belief or reality;
- the normal stories are already human-inspected/revised in the authors'
  construction pipeline;
- the intervention can be confined to adding and validating the two missing
  candidate roles.

This recommendation does **not** mean that the added provenance contrast is an
OpenToM label. It is a new study layer over OpenToM.

## 2. ToMi: clean fallback, weaker natural-data claim

### Official sources and current release

- Paper: Le, Boureau, and Nickel, *Revisiting the Evaluation of Theory of Mind
  through Question Answering*, EMNLP-IJCNLP 2019:
  <https://aclanthology.org/D19-1598/>.
- Official repository: <https://github.com/facebookresearch/ToMi>.
- Official public data archive:
  <https://github.com/facebookresearch/ToMi/blob/master/tomi_balanced_story_types.zip>.
- Generator/state files:
  [`story.py`](https://github.com/facebookresearch/ToMi/blob/master/tomi/story.py),
  [`oracle.py`](https://github.com/facebookresearch/ToMi/blob/master/tomi/oracle.py),
  and [`actions.py`](https://github.com/facebookresearch/ToMi/blob/master/tomi/actions.py).

The repository is archived, uses `master`, and its last code push reported by
GitHub is 2020-08-09. The audited official archive SHA-256 is
`d8389ecf09749b4a49c56752a8ce44afac8c3d363391b5c29c8fa7032613ece6`.

### Unit and direct labels

The released balanced archive contains 5,994 QA blocks per split. In the test
file these collapse exactly to 999 unique narrative contexts, each repeated for
six question types. The accompanying trace groups those contexts into 333
`true_belief`, 333 `false_belief`, and 333 `second_order_false_belief` stories.
Therefore the story—not the QA row—is the cluster unit.

For each generated story, the official generator emits:

- `search`: first-order queried belief;
- `belief`: second-order belief;
- `reality`: current object container;
- `memory`: initial object container.

The official `Oracle` also maintains `direct_beliefs`, `indirect_beliefs`, and
the actual `obj_containers` state. This makes queried belief and reality direct
QA labels and independently derivable from author-released state.

### Why it cannot natively supply the four candidates

The relevant world contains two object containers. In a first-order
false-belief item, those two values are already consumed by queried belief and
reality. A third agent may enter the generated story, but the generator does not
assign that agent a third object-location value or query it as the source of a
distinct candidate. `NoiseAction` generates preferences such as “likes” and
“hates”; these are not location claims.

Any distinct other-source and generic candidates must therefore be inserted and
annotated. Doing so is feasible, but it moves the study away from ToMi's exact
generator semantics. Because ToMi is explicitly templated and the paper/release
predates current concerns about naturalistic narrative evaluation, it is a
useful protocol-development or replication source, not the strongest second
“natural benchmark” for the paper's central consequence claim.

The official README and root licence specify **CC BY-NC 4.0**. Both generator
and public balanced archive were downloadable during this audit.

## 3. Backup and excluded candidates

### BigToM: scientifically interesting, operationally conditional

Primary sources: Gandhi et al., *Understanding Social Reasoning in Language
Models with Language Models*, <https://arxiv.org/abs/2306.15448>, and the
official project page <https://sites.google.com/view/social-reasoning-lms>.

The paper defines a causal template with context, desire, action, percept,
belief, and a causal event. It reports 200 populated templates and 25 conditions
per template, producing 5,000 test items. The correct independent unit is the
template, since the 25 items share its populated variables. Forward-belief
conditions manipulate true versus false percepts and expose two answer values.
The paper's licence appendix states that the dataset is released under MIT.

BigToM is attractive for event diversity, but there is no primary-source
evidence that the release includes a third, mutually distinct other-source
answer plus a matched generic answer. Those roles still need intervention and
annotation. In this audit the official Google Sites endpoint did not yield a
retrievable data artifact, and no author repository was linked from the paper;
therefore current artifact downloadability is **not verified**, even though the
paper states that data, prompts, and evaluation scripts were released. Do not
replace this uncertainty with a third-party mirror. BigToM is a conditional
backup if its official artifact can later be retrieved and inspected.

### Percept-ToMi and Percept-FANToM: annotation precedents, not new sources

Primary source: Jung et al., *Perceptions to Beliefs: Exploring Precursory
Inferences for Theory of Mind in Large Language Models*,
<https://arxiv.org/abs/2407.06004>.

The paper adds perceiver sets for every sentence (ToMi) or utterance (FANToM).
For Percept-ToMi it samples 150 story-question pairs for each of four ToM types,
giving 300 true- and 300 false-belief contexts. For Percept-FANToM it reports
340 true- and 539 false-belief contexts. These annotations are valuable evidence
that source/access labels can be operationalized, and the paper documents manual
verification/correction of ToMi perceiver labels plus explicit joining/leaving
rules for FANToM.

They do not solve this intervention:

- a perceiver list labels access to an information unit, not a distinct answer
  value;
- Percept-ToMi remains a sample/extension of ToMi;
- Percept-FANToM remains an extension of FANToM and cannot serve as an
  independent second data source when FANToM is dataset A;
- an official downloadable dataset artifact and its licence were not verified
  from the paper's primary links in this audit.

Their annotation criteria can inform our codebook, but their labels must not be
presented as our candidate provenance gold labels.

### CCoToM and PDDL-Mind: methods, not benchmark candidates

CCoToM primary sources are <https://arxiv.org/abs/2409.13490> and the official
repository <https://github.com/HKUST-KnowComp/Constrained-Chain-of-ToM>. Its
experiments reuse BigToM and FANToM; it contributes a constrained prompting
chain, not a new independent story corpus or four-role candidate annotation.
GitHub repository metadata did not expose a licence during this audit.

PDDL-Mind primary source is <https://arxiv.org/abs/2604.17819>. It translates
MMToM-QA, MuMA, and FANToM narratives into verified symbolic states. That is a
state-tracking method and a relevant rival explanation, not an independent data
source for this intervention. Its explicit states might later be useful for
checking belief/reality transformations, but they do not supply the required
provenance-bearing and matched-generic candidates.

## 4. Required new annotation layer for OpenToM

The source audit licenses the following *design*, not the validity of any
particular inserted sentence. Before model scoring, freeze a manifest over the
343 `observed=false` normal stories and apply these gates.

### Candidate construction

For each retained story, preserve the official observer belief and reality
verbatim. Propose two new locations at the same semantic granularity as those
gold answers:

- `provenance_rival`: a plausible but false location explicitly attributed to
  a named third information source while the queried observer is absent;
- `generic_rival`: a different plausible but false location introduced through
  a matched non-source-bearing mention.

The intervention must not imply that either new location is reality or that the
queried observer perceived it. The provenance and generic realizations need
matched length, answer-string frequency, number of mentions, insertion
position, syntactic role, and candidate order rotations. Candidate strings must
be mutually distinct and type-compatible containers/locations.

This is necessarily a new experimental manipulation. It must be described as
“OpenToM-derived audited items,” not “OpenToM four-way labels.”

### Blind annotation record

Two annotators, blind to model scores and the predicted model ordering, should
independently label:

1. queried belief after insertion;
2. reality after insertion;
3. provenance role of each added candidate;
4. candidate answer plausibility and common granularity;
5. whether the queried observer had access to either insertion;
6. whether the original question meaning and official belief/reality answers
   remain unchanged;
7. grammaticality and discourse coherence of each realization.

Freeze adjudication before scoring. Use the preregistered gates from the study
plan: provenance Cohen's kappa at least 0.80 and insertion-validity agreement at
least 0.80. In addition, exclude any item for which either annotator changes the
official queried-belief or reality answer, judges either new answer implausible,
or infers that the target learned the inserted information.

### Statistical unit and split discipline

- Cluster/bootstrap by normal OpenToM story ID.
- Keep all surface forms, candidate rotations, and pairwise/full-set variants of
  one story in the same split.
- Do not treat 23 questions/story or OpenToM-L rewrites as independent units.
- Freeze one primary first-order fine-location query per story, or define the
  within-story aggregation rule before scoring.
- Preserve a held-out story set for option-free generation; do not tune mapping
  rules or thresholds on those story IDs.

## 5. Final recommendation and stop rule

**Proceed with OpenToM normal-length, `observed=false`, first-order fine-location
items as dataset B.** Start from the 343 directly supported belief/reality pairs,
then pilot the new provenance/generic annotation on a blinded subset. Promote to
the full intervention only if the two-annotator gates pass and the official
belief/reality labels remain invariant after insertion.

Use ToMi only as a code-path and templated replication fallback. Use BigToM only
after an official artifact is retrieved and its fields are inspected. Do not use
Percept-FANToM as the second dataset, and do not count CCoToM or PDDL-Mind as
datasets.

The claim boundary is strict:

> OpenToM directly supplies the queried false belief and reality for 343
> independent normal stories. It does not directly supply a third
> provenance-bearing answer or a matched generic answer. Any result involving
> those candidates validates our preregistered OpenToM-derived intervention,
> not an untouched original benchmark field.

If blind annotators cannot achieve the preregistered agreement or preserve the
official belief/reality answer, the natural candidate-set branch fails its
validity gate and should stop rather than being rescued by model scoring.

## Audit limitations

- `git clone` encountered TLS termination failures, so repository contents were
  read through official GitHub API and `raw.githubusercontent.com` endpoints.
- The BigToM Google Sites endpoint did not complete during the audit; its release
  and MIT licence are paper-stated, while current file retrieval remains
  unverified.
- No claim is made that the candidate list is an exhaustive census of all ToM
  benchmarks. It is a decision audit of the named, most relevant sources for the
  frozen intervention.
- Repository availability and licences can change; record immutable snapshots
  and preserve licence files when the experiment manifest is frozen.
