from scripts import build_oral_asset_readiness_audit as audit


def test_readiness_uses_joint_v2_assets_without_overwriting_history() -> None:
    assert audit.BRIDGE.name == "four_model_generation_bridge_analysis_joint_v2.json"
    assert audit.LANDSCAPE.name == "model_conditional_landscape_joint_v2.json"
    assert "joint_v2_20261120" in audit.OUT.name
    assert audit.BRIDGE.is_file()
    assert audit.LANDSCAPE.is_file()
    historical = audit.RESULT / "oral_best_paper_asset_readiness_20261011.json"
    assert historical.is_file()
    assert audit.OUT != historical
    source = audit.Path(audit.__file__).read_text(encoding="utf-8")
    assert "reproducibility_lock_20261120" in source
    assert "reproducibility_lock_20261011/research_environment_lock.json" not in source
