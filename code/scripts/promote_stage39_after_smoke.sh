#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

STATUS="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730/stage39_functional_metric_queue_status.md"
RUN_ROOT="runs/stage39_functional_metric_20260730"
LOG="$RUN_ROOT/logs/full.log"
SMOKE_UNIT="tom-stage39-functional-smoke.service"

while ! grep -q 'Phase: `smoke_complete`' "$STATUS" 2>/dev/null; do
  if ! systemctl --user is-active --quiet "$SMOKE_UNIT"; then
    echo "Stage-39 smoke stopped without smoke_complete; refusing full promotion." >&2
    exit 1
  fi
  sleep 60
done

python - <<'PY'
import csv
import json
from pathlib import Path

root = Path("runs/stage39_functional_metric_20260730")
for direction in ("base_to_instruct", "instruct_to_base"):
    decision_path = root / direction / "stage39_functional_covector_runner_decision.json"
    rows_path = root / direction / "stage39_functional_covectors.csv"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    with rows_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert decision["decision"] == "stage39_real_functional_covectors_complete"
    assert decision["n_groups"] == 1 and decision["n_rows"] == 3
    assert len(rows) == 3 and {row["covector_role"] for row in rows} == {"target", "wrong", "random"}
print("Stage-39 bidirectional real smoke promotion gate: PASS")
PY

exec scripts/queue_stage39_functional_metric.sh >> "$LOG" 2>&1
