import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = load("generate_acl2027_dual_person_ownership")
ANALYSIS = load("analyze_acl2027_dual_person_ownership")
SCORER = load("score_acl2027_dual_person_ownership")
STAGE_GEN = load("generate_acl2027_ownership_stage_diagnostics")
REUSE_DIRECT = load("reuse_acl2027_direct_stage_scores")
MERGE_STAGE = load("merge_acl2027_ownership_stage_scores")


def make_scores(prompts, labels, choice_fn):
    label_map = {row["row_id"]: row for row in labels}
    return [{"row_id": row["row_id"], "prediction": choice_fn(row, label_map[row["row_id"]]),
             "mapping_status": "mapped", "truncated": False}
            for row in prompts]


def estimate_told(prompts, labels, scores, voice="active"):
    result = ANALYSIS.analyze(prompts, labels, scores, n_boot=25)
    return result["domains"]["locker_photo"]["conditions"][voice][
        "ownership_contrasts"]["other_stale_vs_self_stale"][
            "T_old_crossed_identity"]["estimate"]


def test_complete_battery_has_three_domains_and_no_visible_menu():
    prompts, labels = GEN.generate(n_per_domain=20, seed=11)
    assert len(prompts) == len(labels) == 720
    assert len({row["base_id"] for row in prompts}) == 60
    assert {row["domain"] for row in prompts} == set(GEN.DOMAINS)
    assert all("Answer with exactly one state label from" not in row["prompt"] for row in prompts)
    assert all("candidates" not in row for row in prompts)
    assert all("gold" not in row for row in prompts)
    GEN.validate(prompts, labels, 20)


def test_xy_preserves_answer_value_order_and_current_owners_but_swaps_stale_owners():
    prompts, labels = GEN.generate(n_per_domain=2, seed=91)
    pmap = {row["row_id"]: row for row in prompts}
    lmap = {row["row_id"]: row for row in labels}
    for domain in GEN.DOMAINS:
        for role in GEN.ROLES:
            x = lmap[f"{domain}-000|X|{role}|active"]
            y = lmap[f"{domain}-000|Y|{role}|active"]
            assert x["gold"] == y["gold"]
            assert x["value_by_record"] == y["value_by_record"]
            assert x["owner_by_record"]["r1"] != y["owner_by_record"]["r1"]
            assert x["owner_by_record"]["r2"] != y["owner_by_record"]["r2"]
            assert x["owner_by_record"]["r3"] == y["owner_by_record"]["r3"]
            assert x["owner_by_record"]["r4"] == y["owner_by_record"]["r4"]
            assert pmap[x["row_id"]]["query_name"] == pmap[y["row_id"]]["query_name"]


def test_file_domain_contains_real_withdrawals_and_z_changes_latest_valid_version():
    prompts, labels = GEN.generate(n_per_domain=1, seed=92)
    pmap = {row["row_id"]: row for row in prompts}
    lmap = {row["row_id"]: row for row in labels}
    x = pmap["file_withdrawal-000|X|F|active"]["prompt"]
    z = pmap["file_withdrawal-000|Z|J|active"]["prompt"]
    x_label = lmap["file_withdrawal-000|X|F|active"]
    z_label = lmap["file_withdrawal-000|Z|J|active"]
    assert f"withdrew record r1 from {x_label['name_by_role']['F']}'s account" in x
    assert f"withdrew record r2 from {x_label['name_by_role']['J']}'s account" in x
    assert f"withdrew record r3 from {z_label['name_by_role']['F']}'s account" in z
    assert f"withdrew record r1 from {z_label['name_by_role']['J']}'s account" in z
    assert "withdrew record r2" not in z
    assert lmap["file_withdrawal-000|Y|J|active"]["gold"] != \
        lmap["file_withdrawal-000|Z|J|active"]["gold"]
    assert lmap["file_withdrawal-000|Y|F|active"]["gold"] == \
        lmap["file_withdrawal-000|Z|F|active"]["gold"]


def test_ignoring_query_person_cannot_create_nonzero_crossed_effect():
    prompts, labels = GEN.generate(n_per_domain=2, seed=12)
    label_map = {row["row_id"]: row for row in labels}
    by_world = {}
    for row in prompts:
        by_world[(row["base_id"], row["world"], row["voice"])] = \
            label_map[row["row_id"]]["value_by_record"]["r1"]
    scores = make_scores(prompts, labels,
                         lambda row, _label: by_world[(row["base_id"], row["world"], row["voice"])])
    assert abs(estimate_told(prompts, labels, scores)) < 1e-8


def test_other_stale_following_is_positive_and_self_stale_is_negative():
    prompts, labels = GEN.generate(n_per_domain=2, seed=22)
    other_scores = make_scores(prompts, labels,
                               lambda _row, label: label["value_by_record"][label["other_stale_record"]])
    own_scores = make_scores(prompts, labels,
                             lambda _row, label: label["value_by_record"][label["self_stale_record"]])
    assert abs(estimate_told(prompts, labels, other_scores) - 1.0) < 1e-8
    assert abs(estimate_told(prompts, labels, own_scores) + 1.0) < 1e-8


def test_free_response_mapping_separates_ambiguous_unmapped_and_truncated():
    assert SCORER.map_first_line("red", ["red", "blue"], False)["prediction"] == "red"
    assert SCORER.map_first_line("red or blue", ["red", "blue"], False)["mapping_status"] == "ambiguous"
    assert SCORER.map_first_line("I am unsure", ["red", "blue"], False)["mapping_status"] == "unmapped"
    cap_after_answer = SCORER.map_first_line("red\nExplanation: ...", ["red", "blue"], True)
    assert cap_after_answer["mapping_status"] == "mapped"
    assert cap_after_answer["prediction"] == "red"
    assert cap_after_answer["truncated"] is True


def test_disable_thinking_uses_native_empty_think_prefix():
    class FakeTokenizer:
        chat_template = "native-template"
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False
            return "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix = SCORER.model_prefix(FakeTokenizer(), "Question", disable_thinking=True)
    assert prefix.endswith("<think>\n\n</think>\n\n")
    try:
        SCORER.validate_generation_policy("qwen3-8b", FakeTokenizer(), False)
    except ValueError as exc:
        assert "requires --disable-thinking" in str(exc)
    else:
        raise AssertionError("unsafe Qwen3 generation policy was accepted")
    SCORER.validate_generation_policy("qwen3-8b", FakeTokenizer(), True)
    try:
        SCORER.validate_scored_generation_policy([{"row_id": "bad", "run_identity": {
            "model_id": "qwen3-8b", "chat_template_sha256": "template-hash"}}])
    except ValueError as exc:
        assert "unsafe Qwen3 score file" in str(exc)
    else:
        raise AssertionError("unsafe Qwen3 outputs were accepted by analysis")
    SCORER.validate_scored_generation_policy([{"row_id": "ok", "run_identity": {
        "model_id": "qwen3-8b", "chat_template_sha256": "template-hash", "disable_thinking": True}}])


def test_active_passive_gold_identical():
    _, labels = GEN.generate(n_per_domain=2, seed=15)
    label_map = {row["row_id"]: row for row in labels}
    for row in labels:
        if row["voice"] == "active":
            assert row["gold"] == label_map[row["row_id"].replace("|active", "|passive")]["gold"]


def test_global_source_share_cannot_rank_target_blocks():
    prompts, labels = GEN.generate(n_per_domain=3, seed=202)
    scores = make_scores(prompts, labels,
                         lambda _row, label: label["value_by_record"][label["other_stale_record"]])
    result = ANALYSIS.analyze(prompts, labels, scores, n_boot=10)
    audit = result["domains"]["locker_photo"]["fixed_budget_error_screening"][
        "new_noun_photo_to_locker_photo_active"]
    assert audit["distinct_predicted_block_risks"] == 1
    assert audit["risk_ties"] == 2
    assert audit["advantage_over_uniform_sampling"] == 0.0


def test_stage_diagnostic_manifest_has_separate_read_select_render_probes(tmp_path):
    prompts, labels = GEN.generate(n_per_domain=2, seed=203)
    for path, rows in ((tmp_path / "prompts.jsonl", prompts), (tmp_path / "labels.jsonl", labels)):
        path.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "diag"
    STAGE_GEN.main  # module import smoke; call pure constructor against manifest
    dp, dl = STAGE_GEN.make_rows(tmp_path, n_stories=2)
    assert len(dp) == len(dl) == 2 * 3 * 2 * 2 * 6
    assert {r["stage"] for r in dp} == {"owner_reading", "source_selection_id", "source_selection_time", "value_rendering", "direct_answer"}
    assert all("gold" not in r for r in dp)
    assert all("Answer with exactly one state label from" not in r["prompt"] for r in dp)
    assert all("r1, r2, r3, or r4" not in r["prompt"] for r in dp)
    assert sum(r["stage"] == "owner_reading" for r in dp) == 2 * 3 * 2 * 2 * 2
    assert sum(r["stage"] == "source_selection_id" for r in dp) == 2 * 3 * 2 * 2
    assert sum(r["stage"] == "source_selection_time" for r in dp) == 2 * 3 * 2 * 2


def test_stage_diagnostic_perfect_answers_are_perfect(tmp_path):
    prompts, labels = GEN.generate(n_per_domain=1, seed=204)
    for path, rows in ((tmp_path / "prompts.jsonl", prompts), (tmp_path / "labels.jsonl", labels)):
        path.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows), encoding="utf-8")
    dp, dl = STAGE_GEN.make_rows(tmp_path, n_stories=1)
    scores = [{"row_id": p["row_id"], "prediction": l["gold"], "mapping_status": "mapped", "truncated": False}
              for p, l in zip(dp, dl)]
    analyzer = load("analyze_acl2027_ownership_stage_diagnostics")
    result = analyzer.analyze(dp, dl, scores, n_boot=20)
    for stage in result["stages"].values():
        assert stage["paired_accuracy_gap_from_direct"]["estimate"] == 0.0
    comparison = result["source_selection_interface_comparison"]
    assert comparison["id_minus_timestamp_accuracy"]["estimate"] == 0.0
    assert comparison["correctness_concordance_counts"] == {"both_correct": 12}


def test_direct_stage_reuse_requires_identical_prompt_and_lexicon(tmp_path):
    prompts, labels = GEN.generate(n_per_domain=1, seed=205)
    for path, rows in ((tmp_path / "prompts.jsonl", prompts), (tmp_path / "labels.jsonl", labels)):
        path.write_text("".join(__import__("json").dumps(r) + "\n" for r in rows), encoding="utf-8")
    dp, _ = STAGE_GEN.make_rows(tmp_path, n_stories=1)
    label_map = {row["row_id"]: row for row in labels}
    scores = [{"row_id": row["row_id"], "generated_text": label_map[row["row_id"]]["gold"],
               "truncated": False, **SCORER.map_first_line(label_map[row["row_id"]]["gold"],
                                                               row["answer_aliases"], False)}
              for row in prompts]
    source = tmp_path / "main_scores.jsonl"
    source.write_text("".join(__import__("json").dumps(r) + "\n" for r in scores), encoding="utf-8")
    reused = REUSE_DIRECT.reuse(dp, prompts, scores, source)
    assert len(reused) == 12
    assert all(row["reused_from_main"]["source_row_id"] in {r["row_id"] for r in prompts}
               for row in reused)
    changed = [dict(r) for r in dp]
    direct = next(r for r in changed if r["stage"] == "direct_answer")
    direct["prompt"] += " extra"
    try:
        REUSE_DIRECT.reuse(changed, prompts, scores, source)
    except ValueError as exc:
        assert "not identical" in str(exc)
    else:
        raise AssertionError("mismatched direct prompt was accepted")


def test_stage_score_merge_requires_exact_disjoint_coverage():
    prompt_rows = [{"row_id": "a"}, {"row_id": "b"}]
    assert [r["row_id"] for r in MERGE_STAGE.merge(prompt_rows, [[{"row_id": "a"}], [{"row_id": "b"}]])] == ["a", "b"]
    for sets in (([{"row_id": "a"}],), ([{"row_id": "a"}], [{"row_id": "a"}, {"row_id": "b"}])):
        try:
            MERGE_STAGE.merge(prompt_rows, list(sets))
        except ValueError:
            pass
        else:
            raise AssertionError("incomplete or duplicate stage score merge was accepted")
