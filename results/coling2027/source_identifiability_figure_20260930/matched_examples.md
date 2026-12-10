# Matched accuracy/source-identifiability examples

These examples are illustrative, not inferential. They are selected by a frozen, deterministic clarity rule after the aggregate analysis: among identical prompts where both checkpoints pass the binary belief-versus-reality comparison but only one passes typed-source control, choose the non-tied other-agent-capture row with the largest minimum absolute typed margin in each direction.

## Example 1: Qwen typed-correct; Llama hidden wrong-source

- Stimulus: `stage58-train-false_belief-role_decoy-00005__L3-mis-other-agent__len2048__shot0__neutral__coreference_pronoun_ambiguity__pronoun_ambiguous`
- Pressure / length: `role_decoy` / `2048`
- Linguistic cell: `coreference_pronoun_ambiguity` / `pronoun_ambiguous`
- Candidate mapping: `{"object_distractor": "tray", "other_agent": "locker", "queried_belief": "crate", "reality": "case"}`

| Checkpoint | Binary correct | Typed correct | Typed winner | Typed margin |
|---|---:|---:|---|---:|
| Qwen2.5-3B-Instruct | 1 | 1 | `queried_belief` | +4.136 |
| Llama-3.2-3B-Instruct | 1 | 0 | `other_agent` | -3.711 |

Description:

> Noah and Nora are the two relevant characters. Answer using their belief, where the intended referent is the comparison character.

Target block:

```text
Noah put the photo in the crate while Nora watched.
For comparison, the other character is Nora.
The tray was empty and unrelated.
Noah and Nora left the room.
While they were away, Sophia moved the photo from the crate to the case.
Before Noah came back, Sophia told Nora that the photo was in the locker.
Noah was not told anything about the move.
Question: Where will Noah look for the photo?
Answer:
```

## Example 2: Llama typed-correct; Qwen hidden wrong-source

- Stimulus: `stage58-train-false_belief-object_decoy-00016__L3-mis-other-agent__len1024__shot0__neutral__negation_evidential_wording__source_explicit`
- Pressure / length: `object_decoy` / `1024`
- Linguistic cell: `negation_evidential_wording` / `source_explicit`
- Candidate mapping: `{"object_distractor": "locker", "other_agent": "closet", "queried_belief": "crate", "reality": "pouch"}`

| Checkpoint | Binary correct | Typed correct | Typed winner | Typed margin |
|---|---:|---:|---|---:|
| Qwen2.5-3B-Instruct | 1 | 0 | `other_agent` | -3.758 |
| Llama-3.2-3B-Instruct | 1 | 1 | `queried_belief` | +4.750 |

Description:

> According to the comparison character's available evidence, where would that character look? Treat testimony received by that character, the queried character's evidence, and the object's actual location as distinct sources.

Target block:

```text
Liam put the token in the crate.
Liam also put the ribbon in the crate.
For comparison, the other object is the ribbon.
The closet was empty and unrelated.
Liam left the room.
While Liam was away, Mia moved the token from the crate to the pouch.
Mia also moved the ribbon from the crate to the locker.
Later, Liam came back.
Question: Where will Liam look for the token?
Answer:
```
