#!/usr/bin/env python3
"""Plan the authorized ACL-2027 runs and draft the authorization files (no model, no inference).

``templates`` writes two authorization drafts under ``--out-dir``, one per
runner schema, filled with every hash the runners check: bank sha256 values,
contract sha256, R5 panel manifest sha256, the checkpoint lists, and the
freeze bundle sha256 that the external timestamp must name. Fields only a
person can supply are left as ``FILL_IN`` and ``status`` is
``draft_not_authorized``, so the runners refuse the drafts as written.

``plan`` writes ``run_plan.json`` and ``run_plan.sh``: the ordered scoring,
R4 generation, and analysis commands for discovery and validation, with
resumable output directories and an estimated duration per step (0.75 s per
scored row, from the engineering smokes). The script never runs them, and it
never plans locked-test steps.

``rehearse`` writes ``rehearsal.sh``: the same steps with every scoring and
generation command switched to an acknowledged discovery-only engineering
smoke, analyses pointed at discovery, and outputs under a scratch directory.
Running it exercises every command and file hand-off without authorization;
nothing it writes is claim-eligible.

``check`` reports what is still missing before the plan can run: an
unregistered or stale freeze bundle, authorization fields not filled in, or a
bank whose hash no longer matches the authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CONTRACT = "acl2027_workspace/behavioral_mainline_contract_20261122.json"
FREEZE_BUNDLE = "acl2027_workspace/r5_olmo_panel_freeze_bundle_20261122.json"
PANEL = "results/coling2027/candidate_set_program_20261008/frozen_model_panel.json"
OLMO_MANIFEST = "runs/acl2027_r5_olmo2_panel_draft_20261122/panel_manifest.json"
OUT_DIR = Path("acl2027_workspace/authorized_run_plan_20261125")
RESULTS = "results/acl2027/behavioral_mainline_authorized"
SECONDS_PER_ROW = 0.75
SPLITS = ("discovery", "validation")
BANKS = {
    "A": "runs/acl2027_behavioral_mainline_banks_draft_20261122/experiment_a_banks.jsonl",
    "B": "runs/acl2027_behavioral_mainline_experiment_b_draft_20261122/experiment_b_banks.jsonl",
    "A_pseudoword": "runs/acl2027_r2_pseudoword_banks_draft_20261122/experiment_a_banks.jsonl",
    "B_pseudoword": "runs/acl2027_r2_pseudoword_experiment_b_draft_20261122/experiment_b_banks.jsonl",
}
# R5 authorization lists one bank per checkpoint run; the R5 runner matches labels from the OLMo audit.
OLMO_BANK_LABELS = {"A": "A_natural", "B": "B_natural", "A_pseudoword": "A_pseudoword", "B_pseudoword": "B_pseudoword"}
FILL = "FILL_IN"


def sha(rel: str) -> str:
    h = hashlib.sha256()
    with (REPO / rel).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def primary_models() -> list[str]:
    return [m["analysis_id"] for m in json.loads((REPO / PANEL).read_text())["models"]]


def olmo_checkpoints() -> list[str]:
    return [c["checkpoint_id"] for c in json.loads((REPO / OLMO_MANIFEST).read_text())["checkpoints"]]


def rows_in(rel: str, splits: tuple[str, ...]) -> int:
    return sum(1 for line in (REPO / rel).open() if any(f'"split": "{s}"' in line for s in splits))


def external_timestamp_stub() -> dict[str, Any]:
    return {"uri": FILL + " (https URL of the registration)", "timestamp": FILL + " (ISO 8601)",
            "verified": False, "artifact_sha256": sha(FREEZE_BUNDLE)}


def templates(out: Path) -> dict[str, Any]:
    bank_sha = [sha(p) for p in BANKS.values()]
    common = {"status": "draft_not_authorized", "scoring_authorized": False, "fixture": False,
              "external_timestamp": external_timestamp_stub(), "contract_sha256": sha(CONTRACT),
              "bank_sha256": bank_sha, "authorized_by": FILL, "notes": FILL}
    primary = {"schema_version": "acl2027_behavioral_mainline_authorization_v1", **common,
               "checkpoints": primary_models(), "splits": list(SPLITS)}
    olmo = {"schema_version": "acl2027_r5_olmo_panel_authorization_v1", **common,
            "panel_manifest_sha256": sha(OLMO_MANIFEST), "checkpoints": olmo_checkpoints(), "splits": list(SPLITS)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "authorization_primary_panel.draft.json").write_text(json.dumps(primary, indent=2) + "\n")
    (out / "authorization_olmo_panel.draft.json").write_text(json.dumps(olmo, indent=2) + "\n")
    instructions = f"""# Completing the authorization drafts

1. Run `python scripts/build_acl2027_r5_olmo_panel_freeze_bundle.py --check` and confirm `stale` is empty.
2. Register `{FREEZE_BUNDLE}` externally. Its sha256 must equal
   `external_timestamp.artifact_sha256` in both drafts: `{sha(FREEZE_BUNDLE)}`.
3. In each draft, fill in `external_timestamp.uri` (https) and `timestamp`, set
   `verified` to true once the registration is public, and fill in `authorized_by`.
4. Set `status` to `externally_timestamped_execution_authorized` and
   `scoring_authorized` to true. Save as `authorization_primary_panel.json` and
   `authorization_olmo_panel.json` next to the drafts.
5. Run `python scripts/plan_acl2027_authorized_runs.py check`.

If any bank, the contract, or the freeze bundle changes after this, regenerate
the drafts: every hash above changes with them.
"""
    (out / "README.md").write_text(instructions)
    return {"written": [str(out / n) for n in ("authorization_primary_panel.draft.json",
                                                "authorization_olmo_panel.draft.json", "README.md")],
            "freeze_bundle_sha256": sha(FREEZE_BUNDLE)}


OLMO_TOKENIZER = "runs/acl2027_r5_olmo2_panel_draft_20261122/tokenizers/olmo2_7b_base"
PSEUDO_CORPUS = "runs/acl2027_r2_pseudoword_corpus_draft_20261122"


def analysis_steps(label: str, bank: str, exp: str, model: str, score_dir: str, r4_dir: str | None,
                   olmo: bool) -> list[dict[str, Any]]:
    steps = []
    common = ["--bank", bank, "--scores", f"{score_dir}/scores.jsonl"]
    gate = ["python", "scripts/analyze_acl2027_behavioral_mainline_gates.py", "--experiment", exp, *common,
            "--output", f"{score_dir}_gates_validation.json"]
    if olmo:
        gate += ["--surface-tokenizer-path", OLMO_TOKENIZER]
    if label.endswith("pseudoword"):
        gate += ["--corpus-dir", PSEUDO_CORPUS]
    steps.append({"kind": "analyze_gates", "model": model, "bank": label, "hours": 0.1, "cmd": gate})
    if exp == "B" and not label.endswith("pseudoword"):
        steps.append({"kind": "analyze_r3", "model": model, "bank": label, "hours": 0.05,
                      "cmd": ["python", "scripts/analyze_acl2027_r3_double_cancellation.py", "--bank", bank,
                              "--model-scores", f"{score_dir}/scores.jsonl", "--output", f"{score_dir}_r3_validation.json"]})
    if r4_dir:
        steps.append({"kind": "analyze_r4", "model": model, "bank": label, "hours": 0.02,
                      "cmd": ["python", "scripts/analyze_acl2027_robustness_r1_r2_r4.py", "r4", *common,
                              "--generations", f"{r4_dir}/generations.jsonl", "--output", f"{r4_dir}_analysis.json"]})
    return steps


def r2_step(label: str, model: str, root: str) -> dict[str, Any]:
    exp = label[0]
    return {"kind": "analyze_r2", "model": model, "bank": label, "hours": 0.05,
            "cmd": ["python", "scripts/analyze_acl2027_robustness_r1_r2_r4.py", "r2", "--experiment", exp,
                    "--bank", BANKS[label], "--scores", f"{root}/{label}/scores.jsonl",
                    "--pseudo-bank", BANKS[label + "_pseudoword"],
                    "--pseudo-scores", f"{root}/{label}_pseudoword/scores.jsonl",
                    "--output", f"{root}/{label}_r2_validation.json"]}


def build_steps(out: Path, results: str) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    auth_p = out / "authorization_primary_panel.json"
    auth_o = out / "authorization_olmo_panel.json"
    RESULTS = results  # noqa: N806 - local override for rehearsal
    for label, bank in BANKS.items():
        n = rows_in(bank, SPLITS)
        exp = "A" if label.startswith("A") else "B"
        for m in primary_models():
            o = f"{RESULTS}/{m}/{label}"
            steps.append({"kind": "score", "panel": "primary", "model": m, "bank": label, "rows": n,
                          "hours": round(n * SECONDS_PER_ROW / 3600, 1), "output": o,
                          "cmd": ["python", "scripts/run_acl2027_behavioral_mainline_scoring.py", "--model-analysis-id", m,
                                  "--bank", bank, "--output-dir", o, "--authorization", str(auth_p), "--splits", *SPLITS,
                                  "--resume"]})
        for c in olmo_checkpoints():
            o = f"{RESULTS}/olmo/{c}/{label}"
            steps.append({"kind": "score", "panel": "olmo", "model": c, "bank": label, "rows": n,
                          "hours": round(n * SECONDS_PER_ROW / 3600, 1), "output": o,
                          "cmd": ["python", "scripts/run_acl2027_r5_olmo_panel_scoring.py", "--checkpoint", c,
                                  "--bank", bank, "--output-dir", o, "--authorization", str(auth_o),
                                  "--splits", *SPLITS, "--resume"]})
        for m in primary_models():
            steps.append({"kind": "r4_generate", "panel": "primary", "model": m, "bank": label, "hours": 0.5,
                          "output": f"{RESULTS}/{m}/{label}_r4",
                          "cmd": ["python", "scripts/run_acl2027_r4_generation_sentinel.py", "--model-analysis-id", m,
                                  "--experiment-label", label, "--bank", bank, "--output-dir",
                                  f"{RESULTS}/{m}/{label}_r4", "--authorization", str(auth_p)]})
        for m in primary_models():
            steps += analysis_steps(label, bank, exp, m, f"{RESULTS}/{m}/{label}", f"{RESULTS}/{m}/{label}_r4", False)
        for c in olmo_checkpoints():
            steps += analysis_steps(label, bank, exp, c, f"{RESULTS}/olmo/{c}/{label}", None, True)
    for label in ("A", "B"):
        for m in primary_models():
            steps.append(r2_step(label, m, f"{RESULTS}/{m}"))
        for c in olmo_checkpoints():
            steps.append(r2_step(label, c, f"{RESULTS}/olmo/{c}"))
    return steps


def write_script(path: Path, steps: list[dict[str, Any]], header: list[str]) -> None:
    lines = ["#!/usr/bin/env bash", *header, "set -euo pipefail", f"cd {shlex.quote(str(REPO))}"]
    for s in steps:
        lines.append(f"echo '[{s['kind']}] {s['model']} {s['bank']} (~{s['hours']} h)'")
        lines.append(" ".join(shlex.quote(x) for x in s["cmd"]))
    path.write_text("\n".join(lines) + "\n")


def plan(out: Path) -> dict[str, Any]:
    steps = build_steps(out, RESULTS)
    total = round(sum(s["hours"] for s in steps), 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_plan.json").write_text(json.dumps({"splits": list(SPLITS), "seconds_per_row": SECONDS_PER_ROW,
                                                   "total_hours_estimate": total, "steps": steps}, indent=2) + "\n")
    write_script(out / "run_plan.sh", steps,
                 ["# Generated by scripts/plan_acl2027_authorized_runs.py plan. Discovery and validation only.",
                  "# Each scoring step resumes; rerunning this script after a crash continues where it stopped.",
                  f"python {shlex.quote(str(REPO / 'scripts/plan_acl2027_authorized_runs.py'))} check --strict"])
    by_kind: dict[str, float] = {}
    for s in steps:
        by_kind[s["kind"]] = round(by_kind.get(s["kind"], 0) + s["hours"], 1)
    return {"steps": len(steps), "total_hours_estimate": total, "hours_by_kind": by_kind,
            "written": [str(out / "run_plan.json"), str(out / "run_plan.sh")]}


SMOKE_ROWS = 24


def drop_option(cmd: list[str], flag: str, n_values: int) -> list[str]:
    if flag not in cmd:
        return cmd
    i = cmd.index(flag)
    return cmd[:i] + cmd[i + 1 + n_values:]


def rehearse(out: Path, scratch: Path) -> dict[str, Any]:
    """Same steps as ``plan``, as discovery-only engineering smokes under ``scratch``."""
    steps = build_steps(out, str(scratch))
    smoke = ["--engineering-smoke", "--acknowledge-exploratory-smoke", "--smoke-rows", str(SMOKE_ROWS)]
    rehearsal = []
    for s in steps:
        cmd = list(s["cmd"])
        if s["kind"] in ("score", "r4_generate"):
            cmd = drop_option(cmd, "--authorization", 1)
            cmd = drop_option(cmd, "--splits", len(SPLITS))
            cmd = [x for x in cmd if x != "--resume"]
            cmd += ["--engineering-smoke", "--acknowledge-exploratory-smoke",
                    "--smoke-rows", str(SMOKE_ROWS if s["kind"] == "score" else 8)]
        else:
            # Smoke rows are discovery only, so the analyses evaluate discovery.
            cmd += ["--evaluation-split", "discovery"]
        rehearsal.append({**s, "cmd": cmd})
    write_script(out / "rehearsal.sh", rehearsal,
                 ["# Generated by scripts/plan_acl2027_authorized_runs.py rehearse.",
                  "# Discovery-only engineering smokes of every planned step; never claim-eligible."])
    return {"steps": len(rehearsal), "scratch": str(scratch), "written": str(out / "rehearsal.sh")}


def check(out: Path) -> dict[str, Any]:
    problems: list[str] = []
    bundle = json.loads((REPO / FREEZE_BUNDLE).read_text())
    stale = [v["path"] for v in bundle["hashes"]["files"].values()
             if not (REPO / v["path"]).is_file() or sha(v["path"]) != v["sha256"]]
    if stale:
        problems.append(f"freeze bundle is stale: {stale[:3]}")
    if not bundle.get("ready_for_registration"):
        problems.append("freeze bundle reports not ready_for_registration")
    for name in ("authorization_primary_panel.json", "authorization_olmo_panel.json"):
        p = out / name
        if not p.is_file():
            problems.append(f"{name} missing (only the draft exists)")
            continue
        a = json.loads(p.read_text())
        text = json.dumps(a)
        if FILL in text:
            problems.append(f"{name} still contains {FILL}")
        if a.get("status") != "externally_timestamped_execution_authorized" or a.get("scoring_authorized") is not True:
            problems.append(f"{name} is not marked authorized")
        ts = a.get("external_timestamp") or {}
        if ts.get("artifact_sha256") != sha(FREEZE_BUNDLE):
            problems.append(f"{name} names a different freeze bundle")
        if ts.get("verified") is not True:
            problems.append(f"{name}: external timestamp not verified")
        missing_banks = [k for k, b in BANKS.items() if sha(b) not in a.get("bank_sha256", [])]
        if missing_banks:
            problems.append(f"{name}: banks not authorized at their current hash: {missing_banks}")
        if a.get("contract_sha256") != sha(CONTRACT):
            problems.append(f"{name}: contract hash differs")
    r1 = REPO / "acl2027_workspace/r1_annotation_packet_20261123/approval.json"
    if not r1.is_file():
        problems.append("R1 approval.json missing: human equivalence check not scored, R1 banks not built")
    return {"ready": not problems, "problems": problems}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("templates", "plan", "rehearse", "check"))
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/acl2027_rehearsal"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--strict", action="store_true", help="check: exit non-zero unless ready")
    args = parser.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else REPO / args.out_dir
    if args.command == "rehearse":
        result = rehearse(out, args.scratch)
    else:
        result = {"templates": templates, "plan": plan, "check": check}[args.command](out)
    print(json.dumps(result, indent=2))
    return 1 if args.command == "check" and args.strict and not result["ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
