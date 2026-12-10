from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "discovery_prompt_interactions",
    ROOT / "scripts/analyze_acl2027_discovery_prompt_interactions.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _row(world: str, task: str, p: int, f: int, h: int) -> dict[str, object]:
    return {
        "stimulus_id": f"{world}__FF01",
        "task_description": task,
        "topology": "object",
        "P": p,
        "F": f,
        "H": h,
    }


def test_analyzer_preserves_model_task_cells(tmp_path: Path) -> None:
    qwen = tmp_path / "qwen.jsonl"
    llama = tmp_path / "llama.jsonl"
    qwen.write_text(
        "\n".join(json.dumps(_row("W1", "minimal", 0, 0, 1)) for _ in range(4)) + "\n"
    )
    llama.write_text(
        "\n".join(json.dumps(_row("W1", "source_complete", 1, 1, 0)) for _ in range(4)) + "\n"
    )
    result = MODULE.analyze({"qwen": str(qwen), "llama": str(llama)})
    assert result["claim_eligible"] is False
    assert result["n_rows"] == 8
    assert result["rates_by_model"]["qwen"]["H"] == 1.0
    assert result["rates_by_task_description"]["source_complete"]["F"] == 1.0
    assert len(result["cells"]) == 2


def test_analyzer_rejects_empty_inputs() -> None:
    try:
        MODULE.analyze({})
    except ValueError as exc:
        assert "no rows" in str(exc)
    else:
        raise AssertionError("empty input must fail closed")
