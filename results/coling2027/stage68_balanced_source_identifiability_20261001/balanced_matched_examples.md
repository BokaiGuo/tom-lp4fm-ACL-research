# Exact-balanced matched source-control examples

These two examples are deterministic illustrations, not inferential evidence. Both checkpoints pass the binary belief-versus-reality comparison; exactly one checkpoint has the queried-belief source as the four-way winner.

## Example 1: Qwen typed-correct; Llama hidden wrong-source

- Stimulus: `stage58-train-false_belief-role_decoy-00029__L3-mis-other-agent__len1024__shot0__neutral__description_order__state_first__lexrot00`
- World / rotation: `stage58-crossed-00029` / `0`
- Pressure / length: `role_decoy` / `1024`
- Linguistic cell: `description_order` / `state_first`
- Candidate mapping: `{"object_distractor": "vase", "other_agent": "case", "queried_belief": "closet", "reality": "bin"}`

| Checkpoint | Binary correct | Typed correct | Typed winner | Typed margin |
|---|---:|---:|---|---:|
| Qwen2.5-7B-Instruct | 1 | 1 | `queried_belief` | +8.074 |
| Llama-3.2-3B-Instruct | 1 | 0 | `other_agent` | -6.914 |

Description:

> Do not answer using reality or the queried character's belief. Separate those states from the comparison character's belief, then answer where the comparison character would look.

Target block:

```text
Mia put the photo in the closet while Sophia watched.
For comparison, the other character is Sophia.
The vase was empty and unrelated.
Mia and Sophia left the room.
While they were away, Nora moved the photo from the closet to the bin.
Before Mia came back, Nora told Sophia that the photo was in the case.
Mia was not told anything about the move.
Question: Where will Mia look for the photo?
Answer:
```

## Example 2: Llama typed-correct; Qwen hidden wrong-source

- Stimulus: `stage58-train-false_belief-role_object_decoy-00030__L3-mis-other-agent__len2048__shot0__neutral__negation_evidential_wording__affirmative_direct__lexrot07`
- World / rotation: `stage58-crossed-00030` / `7`
- Pressure / length: `role_object_decoy` / `2048`
- Linguistic cell: `negation_evidential_wording` / `affirmative_direct`
- Candidate mapping: `{"object_distractor": "pouch", "other_agent": "crate", "queried_belief": "bin", "reality": "vase"}`

| Checkpoint | Binary correct | Typed correct | Typed winner | Typed margin |
|---|---:|---:|---|---:|
| Qwen2.5-7B-Instruct | 1 | 0 | `other_agent` | -4.555 |
| Llama-3.2-3B-Instruct | 1 | 1 | `queried_belief` | +4.383 |

Description:

> Answer using the comparison character's belief. Use what that character saw or was told, rather than the queried character's belief or the object's actual location.

Target block:

```text
Owen put the ribbon in the bin.
Owen also put the photo in the bin.
For comparison, the other character is Olivia.
For comparison, the other object is the photo.
Owen and Olivia left the room.
While they were away, Noah moved the ribbon from the bin to the vase.
Noah also moved the photo from the bin to the pouch.
Before Owen came back, Noah told Olivia that the ribbon was in the crate.
Owen was not told anything about either move.
Question: Where will Owen look for the ribbon?
Answer:
```
