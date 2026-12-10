import json
from pathlib import Path

from scripts.validate_acl2027_external_benchmark_registry import validate


REGISTRY = Path("acl2027_workspace/external_benchmark_registry_20261121.json")


def test_external_registry_is_valid_and_has_unique_ids():
    result = validate(json.loads(REGISTRY.read_text(encoding="utf-8")))
    assert result["valid"], result["errors"]
    assert result["n_benchmarks"] == len(result["benchmark_ids"])


def test_derived_benchmarks_are_not_independent_units():
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    derived = [item for item in registry["benchmarks"] if item["parent_dataset"] is not None]
    assert derived
    assert all(item["independent_unit"] == "parent_benchmark_cluster" for item in derived if item["id"] == "MuSeToM")
