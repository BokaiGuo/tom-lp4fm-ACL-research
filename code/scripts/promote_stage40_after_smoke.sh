#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATUS="results/oral_readiness_pack_20260707/stage37_mathematical_transport_theory_20260730/stage40_typed_response_operator_queue_status.md"
ROOT="runs/stage40_typed_response_operator_20260731"

while ! grep -q 'Phase: `smoke_complete`' "$STATUS" 2>/dev/null; do
  if ! systemctl --user is-active --quiet tom-stage40-response-smoke.service; then
    echo "Stage-40 smoke stopped without promotion; refusing full run." >&2
    exit 1
  fi
  sleep 60
done

python - <<'PY'
import csv, json
from pathlib import Path
root=Path('runs/stage40_typed_response_operator_20260731')
for direction in ('base_to_instruct','instruct_to_base'):
    decision=json.loads((root/direction/'stage40_typed_response_operator_runner_decision.json').read_text())
    with (root/direction/'stage40_typed_response_operator.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    assert decision['n_groups']==1 and decision['n_rows']==16
    assert len(rows)==16
    assert {r['axis_name'] for r in rows}=={'helmert_1','helmert_2','helmert_3','random_norm_matched'}
    assert {float(r['dose_fraction_of_native_applied_norm']) for r in rows}=={-0.5,-0.25,0.25,0.5}
print('Stage-40 bidirectional symmetric smoke gate: PASS')
PY

exec scripts/queue_stage40_typed_response_operator.sh >> "$ROOT/logs/full.log" 2>&1
