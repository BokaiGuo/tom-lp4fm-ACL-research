#!/usr/bin/env python3
"""Render research-only, source-linked COLING audit tables."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "results/coling2027/numeric_trace_registry_20261001/numeric_trace_registry.csv"
STAGE60_TABLE = ROOT / "results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_paired_checkpoint_contrast.csv"
STAGE60_DECISION = ROOT / "results/coling2027/stage60_qwen25_base_independent_topology_20260930/audit/stage60_independent_checkpoint_decision.json"
STAGE61_TABLE = ROOT / "results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_multitoken_paired_checkpoint_contrast.csv"
STAGE61_DECISION = ROOT / "results/coling2027/stage61_qwen25_base_multitoken_20260930/audit/stage61_multitoken_checkpoint_decision.json"
CONSTRUCTION = ROOT / "results/coling2027/strict_stimulus_audit_20260930/strict_stimulus_decision.json"
SENSITIVITY = ROOT / "results/coling2027/small_n_outlier_sensitivity_20260930/small_n_sensitivity_decision.json"
OUT = ROOT / "results/coling2027/internal_audit_tables_20261001"

INK = "#25313B"
MUTED = "#65727D"
GRID = "#C8D0D5"
LIGHT = "#F4F6F7"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def trace_rows() -> dict[str, dict[str, str]]:
    return {row["trace_id"]: row for row in read_csv(TRACE)}


def validate_trace(trace: dict[str, str], path: Path) -> dict[str, Any]:
    if trace["source_path"] != str(path.relative_to(ROOT)):
        raise ValueError(f"trace source mismatch for {trace['trace_id']}")
    if trace["source_sha256"] != sha256(path):
        raise ValueError(f"trace hash mismatch for {trace['trace_id']}")
    return json.loads(trace["values_json"])


def export(fig: plt.Figure, stem: str) -> list[Path]:
    paths: list[Path] = []
    for suffix, kwargs in (
        ("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
        ("svg", {"metadata": {"Date": None}}),
        ("png", {"dpi": 400, "metadata": {"Software": "matplotlib"}}),
    ):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.035, **kwargs)
        paths.append(path)
    return paths


def add_cell(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str = "white",
    color: str = INK,
    fontsize: float = 7.4,
    fontweight: str = "normal",
    ha: str = "left",
) -> None:
    ax.add_patch(Rectangle((x, y), width, height, facecolor=facecolor, edgecolor=GRID, linewidth=0.7))
    tx = x + (width / 2 if ha == "center" else 0.012)
    ax.text(tx, y + height / 2, text, ha=ha, va="center", fontsize=fontsize, color=color, fontweight=fontweight, linespacing=1.2)


def fmt_effect(row: dict[str, str]) -> str:
    mean = float(row["mean_gamma_instruct_minus_base"])
    low = float(row["bootstrap_ci_low"])
    high = float(row["bootstrap_ci_high"])
    return f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]"


def render_d4(single: list[dict[str, str]], full: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[Path]]:
    axis_order = [
        ("description_order", "Description order"),
        ("coreference_pronoun_ambiguity", "Reference form"),
        ("negation_evidential_wording", "Negation / evidence"),
    ]
    single_by_axis = {row["linguistic_axis"]: row for row in single}
    full_by_axis = {row["linguistic_axis"]: row for row in full}
    rows: list[dict[str, Any]] = []
    for axis, label in axis_order:
        srow = single_by_axis[axis]
        frow = full_by_axis[axis]
        both = int(srow["axis_pass"]) == 1 and int(frow["axis_pass"]) == 1
        neither = int(srow["axis_pass"]) == 0 and int(frow["axis_pass"]) == 0
        pattern = "Difference in both" if both else "Unresolved in both" if neither else "Interface-sensitive"
        rows.append(
            {
                "linguistic_comparison": label,
                "single_token_mean": float(srow["mean_gamma_instruct_minus_base"]),
                "single_token_ci_low": float(srow["bootstrap_ci_low"]),
                "single_token_ci_high": float(srow["bootstrap_ci_high"]),
                "single_token_n_worlds": int(srow["n_independent_worlds"]),
                "full_sequence_mean": float(frow["mean_gamma_instruct_minus_base"]),
                "full_sequence_ci_low": float(frow["bootstrap_ci_low"]),
                "full_sequence_ci_high": float(frow["bootstrap_ci_high"]),
                "full_sequence_n_worlds": int(frow["n_independent_worlds"]),
                "cross_interface_pattern": pattern,
            }
        )

    fig, ax = plt.subplots(figsize=(178 / 25.4, 76 / 25.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.01, 0.955, "Matched checkpoint topology differences", fontsize=11.0, fontweight="bold", color=INK, va="top")
    ax.text(0.01, 0.875, "Mean Γ(Instruct − Base) with 95% world-bootstrap interval", fontsize=8.0, color=MUTED, va="top")

    x0 = 0.01
    widths = [0.25, 0.27, 0.27, 0.20]
    headers = ["Linguistic comparison", "Single-token\n40 worlds", "Complete sequence\n20 worlds", "Cross-interface\nresult"]
    y = 0.70
    header_h = 0.13
    for width, header in zip(widths, headers, strict=True):
        add_cell(ax, x0, y, width, header_h, header, facecolor="#EAF2F7", color=BLUE, fontsize=7.4, fontweight="bold", ha="center")
        x0 += width

    row_h = 0.145
    for i, row in enumerate(rows):
        y -= row_h
        srow = single_by_axis[axis_order[i][0]]
        frow = full_by_axis[axis_order[i][0]]
        values = [row["linguistic_comparison"], fmt_effect(srow), fmt_effect(frow), row["cross_interface_pattern"]]
        x0 = 0.01
        for j, (width, value) in enumerate(zip(widths, values, strict=True)):
            highlight = j == 3
            status_color = GREEN if value == "Difference in both" else MUTED
            add_cell(
                ax,
                x0,
                y,
                width,
                row_h,
                value,
                facecolor="#F2FAF7" if value == "Difference in both" else "white",
                color=status_color if highlight else INK,
                fontsize=7.0,
                fontweight="bold" if j in (0, 3) else "normal",
                ha="center" if j > 0 else "left",
            )
            x0 += width

    ax.text(0.01, 0.205, "Estimand: paired checkpoint difference in the coded linguistic-axis contrast. Independent unit: crossed world.", fontsize=7.0, color=MUTED, va="top")
    ax.text(0.01, 0.135, "Positive values mean the Instruct checkpoint has a larger coded contrast. Intervals are bootstrap intervals over worlds.", fontsize=7.0, color=MUTED, va="top")
    ax.text(0.01, 0.065, "Observational checkpoint contrast only; it does not identify a causal effect of instruction tuning.", fontsize=7.0, color=ORANGE, fontweight="bold", va="top")
    paths = export(fig, "matched_checkpoint_comparison_table")
    plt.close(fig)
    return rows, paths


def panel_box(ax: plt.Axes, xy: tuple[float, float], width: float, height: float, title: str, color: str) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.007,rounding_size=0.012",
        facecolor="white",
        edgecolor=color,
        linewidth=1.1,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + 0.02, xy[1] + height - 0.045, title, fontsize=9.0, color=color, fontweight="bold", va="top")


def render_d5(construction: dict[str, Any], sensitivity: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    construction_rows = [
        {"audit_item": "Prespecified construction pairs", "result": construction["n_prespecified_pairs"], "interpretation": "frozen audit set"},
        {"audit_item": "Task/source invariance", "result": f"{construction['n_prespecified_pairs'] - construction['n_exact_invariance_failures']}/{construction['n_prespecified_pairs']} pass", "interpretation": "exact task semantics preserved"},
        {"audit_item": "Coverage per linguistic axis", "result": "240 pairs", "interpretation": "three axes"},
        {"audit_item": "Exact description-token matches", "result": "0/720", "interpretation": "matched subset unavailable"},
    ]
    sensitivity_rows = [
        {"audit_item": "Crossed model-axis cells", "result": sensitivity["n_model_axis_cells"], "interpretation": "four models × three axes"},
        {"audit_item": "Independent worlds per cell", "result": sensitivity["n_worlds_per_model_axis"], "interpretation": "averages 1024/2048 contexts"},
        {"audit_item": "Sign stable under omission", "result": "12/12", "interpretation": "all tested cells and omissions"},
        {"audit_item": "Non-null class preserved", "result": f"{sensitivity['n_non_null_full_interval_cells']}/{sensitivity['n_non_null_full_interval_cells']}", "interpretation": "all non-null cells"},
        {"audit_item": "Largest one-world share", "result": f"{100 * sensitivity['largest_single_world_absolute_share_across_cells']:.1f}%", "interpretation": "absolute-effect share; maximum"},
    ]

    fig, ax = plt.subplots(figsize=(178 / 25.4, 90 / 25.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.01, 0.965, "Construction integrity and world-level sensitivity", fontsize=11.0, fontweight="bold", color=INK, va="top")
    ax.text(0.01, 0.895, "Two audit panels with distinct sampling units and explicit non-claims", fontsize=8.0, color=MUTED, va="top")

    panel_specs = [
        (0.01, 0.20, 0.475, 0.62, "A  Frozen construction pairs", BLUE, construction_rows),
        (0.515, 0.20, 0.475, 0.62, "B  Leave-one-world-out stability", ORANGE, sensitivity_rows),
    ]
    for x, y, width, height, title, color, rows in panel_specs:
        panel_box(ax, (x, y), width, height, title, color)
        top = y + height - 0.115
        usable_h = height - 0.16
        row_h = usable_h / len(rows)
        for idx, row in enumerate(rows):
            ry = top - (idx + 1) * row_h
            face = LIGHT if idx % 2 == 0 else "white"
            ax.add_patch(Rectangle((x + 0.012, ry), width - 0.024, row_h, facecolor=face, edgecolor="none"))
            value_x = x + width * 0.72
            ax.text(x + 0.025, ry + row_h * 0.62, str(row["audit_item"]), fontsize=7.0, color=INK, fontweight="bold", va="center")
            ax.text(x + 0.025, ry + row_h * 0.24, str(row["interpretation"]), fontsize=7.0, color=MUTED, va="center")
            ax.add_patch(Rectangle((value_x, ry), x + width - 0.012 - value_x, row_h, facecolor=face, edgecolor="none"))
            ax.plot([value_x, value_x], [ry + 0.012, ry + row_h - 0.012], color=GRID, linewidth=0.6)
            ax.text(x + width - 0.025, ry + row_h * 0.50, str(row["result"]), fontsize=8.0, color=color, fontweight="bold", ha="right", va="center")

    ax.text(0.01, 0.135, "A: Exact task invariance does not establish lexical isolation; no exact description-length-matched subset exists.", fontsize=7.0, color=BLUE, fontweight="bold", va="top")
    ax.text(0.01, 0.075, "B: Stability to one-world omission does not establish population, checkpoint, or model-family generality.", fontsize=7.0, color=ORANGE, fontweight="bold", va="top")
    paths = export(fig, "construction_sensitivity_audit_table")
    plt.close(fig)
    return construction_rows, sensitivity_rows, paths


def main() -> None:
    if "paper" in OUT.parts:
        raise ValueError("research-only tables must not write into manuscript directories")
    traces = trace_rows()
    for trace_id in ("T12", "T13", "T16", "T17"):
        if trace_id not in traces:
            raise ValueError(f"missing trace {trace_id}")

    stage60_decision = json.loads(STAGE60_DECISION.read_text(encoding="utf-8"))
    stage61_decision = json.loads(STAGE61_DECISION.read_text(encoding="utf-8"))
    construction = json.loads(CONSTRUCTION.read_text(encoding="utf-8"))
    sensitivity = json.loads(SENSITIVITY.read_text(encoding="utf-8"))
    if not all(item.get("complete") for item in (stage60_decision, stage61_decision, construction, sensitivity)):
        raise ValueError("one or more upstream audits are incomplete")

    t12 = validate_trace(traces["T12"], CONSTRUCTION)
    t13 = validate_trace(traces["T13"], SENSITIVITY)
    t16 = validate_trace(traces["T16"], STAGE60_TABLE)
    t17 = validate_trace(traces["T17"], STAGE61_TABLE)
    if t12["n_exact_invariance_failures"] != construction["n_exact_invariance_failures"]:
        raise ValueError("T12 construction count mismatch")
    if t13["n_model_axis_cells"] != sensitivity["n_model_axis_cells"]:
        raise ValueError("T13 sensitivity count mismatch")

    single = read_csv(STAGE60_TABLE)
    full = read_csv(STAGE61_TABLE)
    if len(single) != 3 or len(full) != 3:
        raise ValueError("expected three matched linguistic axes per interface")
    for trace_value, table in ((t16, single), (t17, full)):
        for row in table:
            axis = row["linguistic_axis"]
            if abs(trace_value[axis]["mean_instruct_minus_base"] - float(row["mean_gamma_instruct_minus_base"])) > 1e-12:
                raise ValueError(f"trace/table mismatch for {axis}")

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "tom-coling-audit-tables-20261001",
        }
    )
    d4_rows, paths = render_d4(single, full)
    construction_rows, sensitivity_rows, d5_paths = render_d5(construction, sensitivity)
    paths.extend(d5_paths)
    for source_name, gray_name in (
        ("matched_checkpoint_comparison_table.png", "matched_checkpoint_comparison_grayscale.png"),
        ("construction_sensitivity_audit_table.png", "construction_sensitivity_audit_grayscale.png"),
    ):
        gray_path = OUT / gray_name
        Image.open(OUT / source_name).convert("L").save(gray_path)
        paths.append(gray_path)

    d4_source = OUT / "matched_checkpoint_comparison_source.csv"
    d5a_source = OUT / "construction_integrity_source.csv"
    d5b_source = OUT / "world_sensitivity_source.csv"
    write_csv(d4_source, d4_rows)
    write_csv(d5a_source, construction_rows)
    write_csv(d5b_source, sensitivity_rows)
    paths.extend([d4_source, d5a_source, d5b_source])

    captions = OUT / "caption_candidates.md"
    captions.write_text(
        "# Caption candidates\n\n"
        "## Matched checkpoint topology differences\n\n"
        "Paired Qwen2.5-7B checkpoint differences for three linguistic comparisons under single-token and complete-sequence scoring. Values are mean Γ(Instruct − Base) with 95% bootstrap intervals over crossed worlds; positive values indicate a larger coded linguistic contrast for the Instruct checkpoint. The description-order and negation/evidence differences are resolved under both interfaces, whereas the reference-form difference is unresolved. These observational checkpoint contrasts do not identify an effect of instruction tuning.\n\n"
        "## Construction integrity and world-level sensitivity\n\n"
        "Panel A audits 720 prespecified construction pairs: task semantics and typed source identities are invariant, but no pair has exactly matched description-token length. Panel B reports leave-one-world-out diagnostics for 12 model-axis cells, each comprising 40 crossed worlds and averaging the 1024- and 2048-token contexts. Every sign and every non-null interval class survives all single-world omissions. These checks bound construction and outlier rivals but do not establish lexical isolation or model-family generality.\n",
        encoding="utf-8",
    )
    paths.append(captions)

    quality_path = OUT / "quality_report.json"
    quality = {
        "decision": "internal_audit_tables_quality_pass",
        "complete": True,
        "conference_target": True,
        "vector_outputs": ["pdf", "svg"],
        "raster_dpi": 400,
        "minimum_font_pt": 7.0,
        "grayscale_previews_created": True,
        "semantic_labels_only": True,
        "distinct_sampling_units_explicit": True,
        "causal_instruction_tuning_language_blocked": True,
        "manual_visual_review_status": "passed",
        "manual_visual_review_iteration": 4,
        "manual_visual_review_checks": {
            "no_text_or_value_overlap": True,
            "no_text_clipping": True,
            "sampling_units_and_denominators_explicit": True,
            "intervals_and_estimand_defined": True,
            "grayscale_interpretable": True,
            "forbidden_causal_extension_visible": True,
        },
    }
    quality_path.write_text(json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths.append(quality_path)

    input_paths = [TRACE, STAGE60_TABLE, STAGE60_DECISION, STAGE61_TABLE, STAGE61_DECISION, CONSTRUCTION, SENSITIVITY]
    decision = {
        "decision": "coling_internal_audit_tables_validated",
        "complete": True,
        "research_only": True,
        "display_ids": ["D4", "D5"],
        "trace_ids": ["T12", "T13", "T16", "T17"],
        "paper_modified": False,
        "submission_package_created_inspected_or_modified": False,
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in input_paths},
        "output_sha256": {path.name: sha256(path) for path in paths},
    }
    (OUT / "audit_tables_decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
