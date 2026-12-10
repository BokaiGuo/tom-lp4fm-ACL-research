from __future__ import annotations

import pytest

from scripts.build_cross_dataset_option_free_registry import build_registry


def _row(dataset: str, construction_id: str, cluster_id: str) -> dict[str, str]:
    return {
        "dataset": dataset,
        "construction_id": construction_id,
        "cluster_id": cluster_id,
    }


def test_registry_locks_dataset_roles_and_preserves_clusters() -> None:
    rows = build_registry(
        [_row("FANToM-v1", "FAN-1", "c1")],
        [_row("OpenToM", "OTM-1", "s1")],
    )
    assert rows[0]["dataset_role"] == "fit_and_freeze"
    assert rows[1]["dataset_role"] == "locked_external_test"
    assert {row["cluster_id"] for row in rows} == {"c1", "s1"}


def test_registry_rejects_duplicate_clusters_within_dataset() -> None:
    with pytest.raises(ValueError, match="one row per cluster"):
        build_registry(
            [
                _row("FANToM-v1", "FAN-1", "c1"),
                _row("FANToM-v1", "FAN-2", "c1"),
            ],
            [_row("OpenToM", "OTM-1", "s1")],
        )
