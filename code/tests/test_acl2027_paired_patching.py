from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_ROOT = REPO_ROOT / "acl2027_workspace/error_complete_smoke"
if str(SMOKE_ROOT) not in sys.path:
    sys.path.insert(0, str(SMOKE_ROOT))

from paired_patching import (  # noqa: E402
    DISCOVERY_PREFIXES,
    TEST_PREFIXES,
    build_rewrite_pairs,
    choose_layer,
    hidden_other_agent,
    patch_query_post_gate,
    self_patch_identity_record,
)
from experiment import capture_query_activations  # noqa: E402


class _ToyTokenizer:
    """Whitespace tokenizer sufficient to expose sequence-context drift."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [int(piece) for piece in text.split()]

    def __call__(
        self,
        texts: list[str],
        *,
        add_special_tokens: bool,
        padding: bool,
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        del add_special_tokens, return_tensors
        encoded = [self.encode(text) for text in texts]
        width = max(len(row) for row in encoded)
        if not padding and any(len(row) != width for row in encoded):
            raise ValueError("Toy tokenizer requires padding for unequal rows")
        padded = [[0] * (width - len(row)) + row for row in encoded]
        masks = [[0] * (width - len(row)) + [1] * len(row) for row in encoded]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _LengthSensitiveToyModel(torch.nn.Module):
    """Makes the hook input depend on full sequence length.

    A causal production model should differ only numerically between a
    prompt-only run and a prompt-plus-continuation run.  This deterministic
    toy magnifies that difference so the unit test catches context mismatch.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.down_proj = torch.nn.Identity()
        self.model.layers = torch.nn.ModuleList([layer])

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        use_cache: bool,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        batch, sequence_length = input_ids.shape
        positions = torch.arange(sequence_length, dtype=torch.float32).view(1, -1)
        values = torch.stack(
            (
                input_ids.float(),
                torch.full((batch, sequence_length), float(sequence_length)),
                positions.expand(batch, -1),
                input_ids.float() + float(sequence_length),
            ),
            dim=-1,
        )
        logits = self.model.layers[0].mlp.down_proj(values)
        return SimpleNamespace(logits=logits[:, -logits_to_keep:, :])


def _toy_row() -> dict[str, str]:
    return {
        "prompt": "10 20 30",
        "stimulus_id": "toy-stimulus",
        "candidate_answers_json": (
            '{"queried_belief":"41","reality":"42",'
            '"other_agent":"43","object_distractor":"44"}'
        ),
    }


class PairedPatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = REPO_ROOT / (
            "runs/coling2027_fresh_bridge_replication_20261009/"
            "llama32_3b_bf16_complete_sequence_scores.csv"
        )
        with path.open(encoding="utf-8", newline="") as handle:
            cls.rows = list(csv.DictReader(handle))

    def test_pairs_are_world_disjoint_and_candidate_matched(self) -> None:
        pairs = build_rewrite_pairs(self.rows, seed=20261119)
        discovery = [pair for pair in pairs if pair.split == "discovery"]
        test = [pair for pair in pairs if pair.split == "test"]
        self.assertGreaterEqual(len(discovery), 6)
        self.assertGreaterEqual(len(test), 6)
        self.assertTrue(all(pair.world in DISCOVERY_PREFIXES for pair in discovery))
        self.assertTrue(all(pair.world in TEST_PREFIXES for pair in test))
        self.assertFalse({pair.world for pair in discovery} & {pair.world for pair in test})
        self.assertTrue(all(hidden_other_agent(pair.hidden) for pair in pairs))
        self.assertTrue(
            all(pair.correct["predicted_source_kind"] == "queried_belief" for pair in pairs)
        )
        self.assertTrue(
            all(
                pair.hidden["candidate_answers_json"]
                == pair.correct["candidate_answers_json"]
                for pair in pairs
            )
        )

    def test_layer_selection_prioritizes_two_direction_floor(self) -> None:
        records = []
        for layer, forward, reverse, delta in (
            (4, [1, 1], [0, 0], 10.0),
            (8, [1, 0], [1, 0], 1.0),
            (12, [1, 1], [1, 0], 0.5),
        ):
            for value in forward:
                records.append(
                    {
                        "layer": layer,
                        "direction": "correct_to_hidden",
                        "exact_transfer": value,
                        "oriented_margin_delta": delta,
                    }
                )
            for value in reverse:
                records.append(
                    {
                        "layer": layer,
                        "direction": "hidden_to_correct",
                        "exact_transfer": value,
                        "oriented_margin_delta": delta,
                    }
                )
        selected, _ = choose_layer(records)
        self.assertEqual(selected, 12)

    def test_query_patch_changes_only_final_query_position(self) -> None:
        down_proj = torch.nn.Identity()
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=down_proj))]
            )
        )
        values = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
        donor = torch.tensor([-1.0, -2.0, -3.0, -4.0])
        with patch_query_post_gate(model, 0, donor, candidate_token_count=2):
            changed = down_proj(values)
        expected = values.clone()
        expected[:, 3, :] = donor
        torch.testing.assert_close(changed, expected)

    def test_capture_uses_exact_candidate_scoring_context(self) -> None:
        model = _LengthSensitiveToyModel()
        tokenizer = _ToyTokenizer()
        captured = capture_query_activations(
            model,
            tokenizer,
            torch.device("cpu"),
            [_toy_row()],
            [0],
        )

        # The scored sequence is prompt(3) + candidate(1), and the query is
        # position 2.  Capturing from a prompt-only length-3 pass would return
        # [30, 3, 2, 33] and must therefore fail this assertion.
        expected = torch.tensor([30.0, 4.0, 2.0, 34.0])
        torch.testing.assert_close(torch.from_numpy(captured[0][0]), expected)

    def test_captured_state_is_identity_at_same_scoring_position(self) -> None:
        model = _LengthSensitiveToyModel()
        tokenizer = _ToyTokenizer()
        row = _toy_row()
        captured = capture_query_activations(
            model,
            tokenizer,
            torch.device("cpu"),
            [row],
            [0],
        )[0][0]
        prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
        candidate_tokens = [41, 42, 43, 44]
        input_ids = torch.tensor(
            [prompt_ids + [token] for token in candidate_tokens], dtype=torch.long
        )
        attention_mask = torch.ones_like(input_ids)
        baseline = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=2,
            use_cache=False,
        ).logits
        with patch_query_post_gate(
            model,
            0,
            torch.from_numpy(captured),
            candidate_token_count=1,
        ):
            self_patched = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=2,
                use_cache=False,
            ).logits
        torch.testing.assert_close(self_patched, baseline, rtol=0, atol=0)

    def test_self_patch_identity_record_is_a_noop_gate(self) -> None:
        recipient = {
            "crossed_item_id": "world-1",
            "stimulus_id": "stimulus-1",
        }
        baseline = {
            "queried_belief": -1.0,
            "reality": -2.0,
            "other_agent": -3.0,
            "object_distractor": -4.0,
        }
        patched = dict(baseline)
        record = self_patch_identity_record(
            recipient, 8, baseline, patched, tolerance=1e-6
        )
        self.assertEqual(record["winner_identity"], 1)
        self.assertEqual(record["within_tolerance"], 1)
        self.assertEqual(record["max_candidate_abs_logprob_difference"], 0.0)


if __name__ == "__main__":
    unittest.main()
