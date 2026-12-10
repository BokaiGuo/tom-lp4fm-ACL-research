from __future__ import annotations

import tempfile
import unittest
import json
from dataclasses import asdict
from pathlib import Path

from scripts.audit_prompt_pack_tokenizer import build_report
from tom_experiment.scoring import aggregate_scores, score_candidate_logprobs, score_mock
from tom_experiment.stimuli import (
    CORE_INFO_LEVELS,
    Item,
    INFO_LEVELS,
    build_descriptions,
    build_stimulus_row,
    generate_stimuli,
    make_item,
    read_jsonl,
    token_len,
    write_jsonl,
)
from scripts.run_same_length_patching import _surface_positions


ROOT = Path(__file__).resolve().parents[1]
PROMPT_PACK = ROOT / "prompt_packs" / "tom_task_info_frozen_prompt_pack_qwen2.json"


class StimulusGenerationTests(unittest.TestCase):
    def test_descriptions_are_length_matched_without_tokenizer(self) -> None:
        descriptions = build_descriptions(["L0", "L1", "L2", "L3"], tokenizer=None)
        counts = {level: desc.token_count for level, desc in descriptions.items()}
        self.assertEqual(len(set(counts.values())), 1, counts)
        self.assertTrue(all(desc.length_matched for desc in descriptions.values()))

    def test_false_belief_item_has_distinct_belief_and_reality(self) -> None:
        import random

        item = make_item(random.Random(7), 0, item_type="false_belief")
        self.assertNotEqual(item.belief_answer, item.reality_answer)
        self.assertEqual(item.belief_answer, item.source)
        self.assertEqual(item.reality_answer, item.target)
        self.assertTrue(item.target_block.endswith("Answer:"))

    def test_target_block_stays_fixed_across_info_levels(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=3,
            info_levels=["L0", "L3", "L3-mis-reality"],
            context_lengths=[160],
            shots_values=[0],
            padding_types=["neutral"],
        )
        self.assertEqual(len(rows), 3)
        target_blocks = {row.target_block for row in rows}
        self.assertEqual(len(target_blocks), 1)
        example_ids = {row.example_item_ids for row in rows}
        self.assertEqual(len(example_ids), 1)
        padding_texts = {row.padding_text for row in rows}
        self.assertEqual(len(padding_texts), 1)
        self.assertTrue(all(row.prompt.endswith("Answer:") for row in rows))

    def test_story_query_token_positions_are_story_local(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=31,
            pressure_types=["object_decoy"],
            info_levels=["L3"],
            context_lengths=[256],
            shots_values=[0],
            padding_types=["neutral"],
        )
        row = rows[0]
        positions = json.loads(row.token_positions_json)
        story_start = positions["target_block_start"]["char_index"]

        self.assertGreaterEqual(
            positions["story_object_name_initial"]["char_index"], story_start
        )
        self.assertGreater(
            positions["query_object_name"]["char_index"],
            positions["story_object_name_initial"]["char_index"],
        )
        self.assertGreaterEqual(
            len(positions["story_object_name_all"]["token_prefix_lens"]), 3
        )

        row_dict = asdict(row)
        self.assertEqual(
            len(_surface_positions(row_dict, "initial_belief_binding", 256, 7)),
            3,
        )
        self.assertEqual(
            len(_surface_positions(row_dict, "query_binding", 256, 7)),
            2,
        )
        self.assertGreaterEqual(
            len(_surface_positions(row_dict, "story_object_name_all", 256, 7)),
            3,
        )

    def test_default_generation_is_narrow_l0_to_l3_false_belief(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=9,
            context_lengths=[180],
            shots_values=[0],
            padding_types=["neutral"],
        )
        self.assertEqual([row.info_level for row in rows], list(CORE_INFO_LEVELS))
        self.assertTrue(all(row.item_type == "false_belief" for row in rows))
        self.assertTrue(all(row.single_token_answers for row in rows))
        self.assertTrue(all(row.belief_answer_token_count == 1 for row in rows))

    def test_multi_token_answer_candidates_can_be_rejected(self) -> None:
        item = Item(
            item_id="manual-test-item",
            split="test",
            item_type="false_belief",
            pressure_type="easy",
            pressure_level="none",
            agent_queried="Alice",
            agent_other="Brian",
            object_name="coin",
            source="two words",
            target="box",
            belief_answer="two words",
            reality_answer="box",
            foil_answer="box",
            target_block=(
                "Alice put the coin in the two words.\n"
                "Alice left the room.\n"
                "While Alice was away, Brian moved the coin from the two words to the box.\n"
                "Later, Alice came back.\n"
                "Question: Where will Alice look for the coin?\n"
                "Answer:"
            ),
        )
        description = build_descriptions(["L0"])["L0"]
        with self.assertRaises(ValueError):
            build_stimulus_row(
                item=item,
                description=description,
                context_target_tokens=120,
                padding_type="neutral",
                shots=0,
                seed=1,
            )

    def test_write_read_and_mock_score(self) -> None:
        rows = generate_stimuli(
            n_items=2,
            seed=4,
            info_levels=["L0", "L3"],
            context_lengths=[180],
            shots_values=[0],
            padding_types=["neutral"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stimuli_path = tmp_path / "stimuli.jsonl"
            score_path = tmp_path / "scores.csv"
            summary_path = tmp_path / "summary.csv"
            write_jsonl(rows, stimuli_path)
            loaded = read_jsonl(stimuli_path)
            self.assertEqual(len(loaded), len(rows))
            scored = score_mock(stimuli_path, score_path)
            self.assertEqual(len(scored), len(rows))
            summary = aggregate_scores(score_path, summary_path)
            self.assertEqual(len(summary), 2)
            self.assertTrue(score_path.exists())
            self.assertTrue(summary_path.exists())

    def test_score_external_candidate_logprobs(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=10,
            info_levels=["L0"],
            context_lengths=[180],
            shots_values=[0],
            padding_types=["neutral"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / "model_outputs.jsonl"
            score_path = tmp_path / "scores.csv"
            row = asdict(rows[0])
            row["model"] = "external-test-model"
            row["candidate_logprobs"] = {
                "belief": -0.5,
                "reality": -1.75,
                "foil": -1.75,
                "instruction_target": -0.5,
            }
            input_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            scored = score_candidate_logprobs(input_path, score_path)
            self.assertEqual(len(scored), 1)
            self.assertEqual(scored[0]["model"], "external-test-model")
            self.assertAlmostEqual(scored[0]["belief_margin"], 1.25)
            self.assertEqual(scored[0]["tom_correct"], 1)
            self.assertIn("binding_margin", scored[0])

    def test_hard_pressure_generation_adds_typed_candidates(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=12,
            pressure_types=["role_decoy", "object_decoy", "role_object_decoy"],
            info_levels=["L0", "L3-mis-object"],
            context_lengths=[260],
            shots_values=[0],
            padding_types=["neutral"],
        )
        self.assertEqual(len(rows), 6)
        pressure_types = {row.pressure_type for row in rows}
        self.assertEqual(
            pressure_types, {"role_decoy", "object_decoy", "role_object_decoy"}
        )
        for row in rows:
            candidates = json.loads(row.candidate_answers_json)
            self.assertEqual(
                set(candidates),
                {"queried_belief", "reality", "other_agent", "object_distractor"},
            )
            self.assertEqual(len(set(candidates.values())), 4, candidates)
            self.assertTrue(row.other_agent_answer)
            self.assertTrue(row.distractor_answer)
            self.assertTrue(row.token_positions_json)
            self.assertTrue(row.transformation_type)
            invariant = json.loads(row.invariant_factors_json)
            transformed = json.loads(row.transformed_factors_json)
            self.assertIn("queried_agent", invariant)
            if row.pressure_type == "role_decoy":
                self.assertIn("role_decoy_invariant", row.transformation_type)
                self.assertIn("other_agent", transformed)
            elif row.pressure_type == "object_decoy":
                self.assertIn("object_decoy_invariant", row.transformation_type)
                self.assertIn("object_distractor", transformed)
            else:
                self.assertIn("role_decoy_invariant", row.transformation_type)
                self.assertIn("object_decoy_invariant", row.transformation_type)
        mis_object_rows = [row for row in rows if row.info_level == "L3-mis-object"]
        self.assertTrue(mis_object_rows)
        self.assertTrue(
            all(row.instruction_target_kind == "object_distractor" for row in mis_object_rows)
        )
        self.assertTrue(
            all("policy_equivariant" in row.transformation_type for row in mis_object_rows)
        )
        self.assertTrue(
            all("policy_target" in json.loads(row.transformed_factors_json) for row in mis_object_rows)
        )

    def test_hard_pressure_mock_summary_reports_typed_rates(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=14,
            pressure_types=["role_decoy", "object_decoy"],
            info_levels=["L0", "L3-mis-other-agent", "L3-mis-object"],
            context_lengths=[260],
            shots_values=[0],
            padding_types=["neutral"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stimuli_path = tmp_path / "stimuli.jsonl"
            score_path = tmp_path / "scores.csv"
            summary_path = tmp_path / "summary.csv"
            write_jsonl(rows, stimuli_path)
            scored = score_mock(stimuli_path, score_path)
            self.assertTrue(all("binding_margin" in row for row in scored))
            self.assertTrue(all("ledger_expected_failure" in row for row in scored))
            self.assertTrue(any(row["typed_argmax"] == "other_agent" for row in scored))
            self.assertTrue(
                any(row["typed_argmax"] == "object_distractor" for row in scored)
            )
            self.assertTrue(
                any(row["ledger_expected_failure"] == 1 for row in scored)
            )
            summary = aggregate_scores(score_path, summary_path)
            self.assertTrue(summary)
            self.assertTrue(all("wrong_agent_rate" in row for row in summary))
            self.assertTrue(all("object_confusion_rate" in row for row in summary))
            self.assertTrue(
                all("ledger_expected_failure_rate" in row for row in summary)
            )

    def test_padding_hits_requested_length_when_possible(self) -> None:
        rows = generate_stimuli(
            n_items=1,
            seed=5,
            info_levels=["L0"],
            context_lengths=[220],
            shots_values=[0],
            padding_types=["neutral"],
        )
        row = rows[0]
        self.assertEqual(token_len(row.prompt), row.context_actual_tokens)
        self.assertTrue(row.context_length_hit)

    def test_qwen_frozen_pack_matches_generator_with_qwen_tokenizer(self) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-7B-Instruct",
                use_fast=True,
                local_files_only=True,
            )
        except OSError:
            self.skipTest("Qwen/Qwen2.5-7B-Instruct tokenizer is not cached")

        with PROMPT_PACK.open("r", encoding="utf-8") as handle:
            pack = json.load(handle)
        legacy_levels = ("L0", "L1", "L2", "L3", "L3-mis-reality")
        descriptions = build_descriptions(legacy_levels, tokenizer=tokenizer)
        for level in legacy_levels:
            if level == "L3-mis":
                continue
            self.assertEqual(
                pack["levels"][level]["frozen_description"],
                descriptions[level].text,
            )

    def test_qwen_frozen_pack_audit_passes_with_qwen_tokenizer(self) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers is not installed")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-7B-Instruct",
                use_fast=True,
                local_files_only=True,
            )
        except OSError:
            self.skipTest("Qwen/Qwen2.5-7B-Instruct tokenizer is not cached")

        report = build_report(
            pack_path=PROMPT_PACK,
            tokenizer_name="Qwen/Qwen2.5-7B-Instruct",
            tokenizer=tokenizer,
            max_description_spread=0,
            skip_generator_crosscheck=False,
            levels=("L0", "L1", "L2", "L3", "L3-mis-reality"),
        )
        self.assertTrue(report["passes"], report["failures"])
        self.assertEqual(report["description_token_spread"], 0)
        self.assertEqual(
            report["single_token_container_count"],
            report["container_count"],
        )


if __name__ == "__main__":
    unittest.main()
