#!/usr/bin/env python3
"""Build a self-contained anonymous LP4FM source bundle."""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "lp4fm2026"
OUT = PAPER / "submission_bundle"


def copy_tree(relative: str) -> None:
    source = PAPER / relative
    target = OUT / relative
    shutil.copytree(source, target, dirs_exist_ok=True)


def copy_file(source: Path, relative: str, root: Path = OUT) -> None:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    external = {
        "results/oral_readiness_pack_20260707/source_accessibility_saturation_theory/source_accessibility_saturation_theorem.tex": "source_accessibility_saturation_theorem.tex",
        "results/oral_readiness_pack_20260707/linguistic_validity_annotation_20260804/independent_agent_review_20260820/independent_lva_table.tex": "linguistic_validity_table.tex",
        "results/oral_readiness_pack_20260707/affine_gain_null_audit_20260805/affine_gain_invariance_theorem.tex": "affine_gain_invariance_theorem.tex",
        "results/oral_readiness_pack_20260707/stage57_construction_transport_20260820/paper_artifacts/stage57_construction_transport_table.tex": "construction_transport_table.tex",
    }
    paper_generated = PAPER / "generated"
    if paper_generated.exists():
        shutil.rmtree(paper_generated)
    paper_generated.mkdir()
    for source_relative, target_name in external.items():
        copy_file(ROOT / source_relative, target_name, root=paper_generated)

    for relative in ("sections", "tables"):
        copy_tree(relative)
    for figure in ("figure_source_routing.pdf", "figure_empirical_evidence.pdf"):
        copy_file(PAPER / "figures" / figure, f"figures/{figure}")
    for name in ("main.tex", "checklist.tex", "references.bib", "neurips_2026.sty"):
        copy_file(PAPER / name, name)

    generated = OUT / "generated"
    generated.mkdir()
    for _, target_name in external.items():
        copy_file(PAPER / "generated" / target_name, f"generated/{target_name}")

    readme = OUT / "README_SUBMISSION.md"
    readme.write_text(
        "# LP4FM 2026 Anonymous Source Bundle\n\n"
        "This directory is self-contained: generated LaTeX evidence tables used by the manuscript "
        "are copied into `generated/` and all section inputs use relative paths.\n\n"
        "Build with `latexmk -pdf -interaction=nonstopmode main.tex`. The bundle contains no model "
        "weights, author metadata, local absolute paths, or review snapshots.\n",
        encoding="utf-8",
    )

    manifest_lines = []
    for path in sorted(p for p in OUT.rglob("*") if p.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {path.relative_to(OUT)}")
    (OUT / "SHA256SUMS").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"built {OUT}")


if __name__ == "__main__":
    main()
