import json
from pathlib import Path

from scripts.audit_acl2027_external_benchmark_snapshots import audit_item


ROOT = Path.cwd()


def test_opentom_snapshot_hashes_are_detected():
    registry = json.loads(Path("acl2027_workspace/external_benchmark_registry_20261121.json").read_text())
    item = next(entry for entry in registry["benchmarks"] if entry["id"] == "OpenToM-normal")
    result = audit_item(ROOT, item)
    assert result["local_file_count"] >= 3
    assert result["all_declared_hashes_match"] is True
    assert result["snapshot_ready"] is True


def test_snapshot_audit_never_promotes_human_gate():
    registry = json.loads(Path("acl2027_workspace/external_benchmark_registry_20261121.json").read_text())
    for item in registry["benchmarks"]:
        assert audit_item(ROOT, item)["primary_gate_eligible_now"] is False
