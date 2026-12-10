#!/usr/bin/env python3
"""Audit the LP4FM manuscript for story, evidence, and claim alignment."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "lp4fm2026"
SECTIONS = PAPER / "sections"
OUT = (
    ROOT
    / "results"
    / "oral_readiness_pack_20260707"
    / "lp4fm2026_manuscript_assembly"
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    human_audit = PAPER / "FORMAL_HUMAN_ARGUMENT_AUDIT_20260825.md"
    tex_files = [
        PAPER / "main.tex",
        *sorted(SECTIONS.glob("*.tex")),
        *sorted((PAPER / "tables").glob("*.tex")),
    ]
    text = "\n".join(path.read_text(encoding="utf-8") for path in tex_files)
    normalized_text = " ".join(text.lower().split())
    pdf = PAPER / "main.pdf"
    pdf_text = subprocess.check_output(["pdftotext", str(pdf), "-"]).decode(
        "utf-8", errors="replace"
    )
    pdfinfo = subprocess.check_output(["pdfinfo", str(pdf)]).decode("utf-8")
    log_text = (PAPER / "main.log").read_text(encoding="utf-8", errors="replace")
    font_text = subprocess.check_output(["pdffonts", str(pdf)]).decode(
        "utf-8", errors="replace"
    )
    pages_match = re.search(r"^Pages:\s+(\d+)$", pdfinfo, re.MULTILINE)
    pages = int(pages_match.group(1)) if pages_match else None
    page_texts = []
    if pages is not None:
        for page in range(1, pages + 1):
            page_texts.append(
                subprocess.check_output(
                    ["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"]
                ).decode("utf-8", errors="replace")
            )
    references_page = next(
        (index + 1 for index, value in enumerate(page_texts) if re.search(r"^References$", value, re.MULTILINE)),
        None,
    )
    appendix_page = next(
        (index + 1 for index, value in enumerate(page_texts) if "Experimental Coverage" in value),
        None,
    )
    checklist_page = next(
        (index + 1 for index, value in enumerate(page_texts) if "NeurIPS Paper Checklist" in value),
        None,
    )
    # References do not count toward the workshop's main-text limit. If the
    # References heading starts a page, count only the preceding pages; if
    # main-text prose appears above it, conservatively count that shared page.
    main_text_pages = None
    if references_page is not None:
        reference_page_text = page_texts[references_page - 1]
        before_references = reference_page_text.split("References", 1)[0]
        has_main_text_before_references = bool(
            re.search(r"[A-Za-z]{3,}", before_references)
        )
        main_text_pages = references_page if has_main_text_before_references else references_page - 1
    appendix_sections = (SECTIONS / "appendix.tex").read_text(encoding="utf-8").count("\\section{")
    generated_tables = list((PAPER / "tables").glob("*.tex"))
    # Inspect actual LaTeX table-header rows rather than matching prose such as
    # "95% CI" in a results paragraph. A scientific caption or sentence may
    # legitimately name the uncertainty convention; only opaque table columns
    # should fail this check.
    table_header_text = "\n".join(
        line.strip()
        for path in (PAPER / "tables").glob("*.tex")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().endswith("\\\\") and "&" in line
    )
    table_source_files = [
        *sorted((PAPER / "tables").glob("*.tex")),
        *sorted((PAPER / "generated").glob("*table.tex")),
    ]
    captions_before_tables = all(
        (
            content.find(r"\caption{") >= 0
            and content.find(r"\begin{tabular") >= 0
            and content.find(r"\caption{") < content.find(r"\begin{tabular")
        )
        for content in (
            path.read_text(encoding="utf-8") for path in table_source_files
        )
    )
    generic_table_headers = (
        "Estimate &",
        "95\\% CI &",
        "Gate &",
        "Sign &",
        "Control gates",
        "Predicate gates",
        "MAE / gain",
        "Uncertainty range",
        "Gain vs. mean",
    )
    citation_keys = {
        key.strip()
        for match in re.finditer(r"\\cite\w*\{([^}]+)\}", text)
        for key in match.group(1).split(",")
    }
    bibliography_text = (PAPER / "references.bib").read_text(encoding="utf-8")
    bibliography_keys = set(re.findall(r"@\w+\{([^,]+),", bibliography_text))
    metadata_author = re.search(r"^Author:[ \t]*([^\r\n]*)$", pdfinfo, re.MULTILINE)
    embedded_columns = [
        line.split()
        for line in font_text.splitlines()[2:]
        if line.strip()
    ]

    forbidden_internal = (
        "Stage-",
        "Stage ",
        "runner-ready",
        "smoke validated",
        "waiting_for_gpu",
        "execution plan",
    )
    forbidden_source_artifacts = (
        "/home/",
        "../../results/",
        "stage57_",
        "stage51_",
        "stage52_",
    )
    story_terms = (
        "accuracy alone cannot distinguish",
        "pooled wording effects do not transfer across scenario pools",
        "source effects depend on linguistic realization",
        "compound constructions show subadditive composition",
        "independent confirmation and checkpoint specificity",
    )
    exact_results = ("4.609", "3.771", "4.190", "6.722", "1.334")
    blocked_claims = (
        "leaving the operator unidentified",
        "instruction tuning alone is not sufficient",
        "not causal source control",
        "without transferring control of the answer source",
    )

    checks = {
        "pdf_exists": pdf.is_file() and pdf.stat().st_size > 0,
        "anonymous_pdf_metadata": metadata_author is not None
        and metadata_author.group(1).strip() in {"", "Anonymous Authors"},
        "all_pdf_fonts_embedded": bool(embedded_columns)
        and all("yes" in columns for columns in embedded_columns),
        "no_type3_pdf_fonts": "Type 3" not in font_text,
        "latex_log_clean": not re.search(
            r"undefined references|undefined citations|multiply defined|overfull \\hbox|overfull \\vbox",
            log_text,
            re.IGNORECASE,
        ),
        "citation_keys_closed": citation_keys == bibliography_keys,
        "no_reader_facing_stage_ids": not re.search(
            r"\bstage[- ]?\d+\b", pdf_text, re.IGNORECASE
        ),
        "reader_facing_table_headers": not any(
            header in table_header_text for header in generic_table_headers
        ),
        "table_captions_before_tabular": captions_before_tables,
        "double_blind_2026_notice": "Submitted to 40th Conference on Neural Information Processing Systems (NeurIPS 2026)." in pdf_text,
        "within_full_paper_main_text_budget": main_text_pages is not None and main_text_pages <= 9,
        "checklist_after_appendix": appendix_page is not None and checklist_page is not None and checklist_page > appendix_page,
        "checklist_complete": "\\answerTODO" not in (PAPER / "checklist.tex").read_text(encoding="utf-8") and "\\justificationTODO" not in (PAPER / "checklist.tex").read_text(encoding="utf-8"),
        "checklist_instructions_removed": "BEGIN INSTRUCTIONS" not in (PAPER / "checklist.tex").read_text(encoding="utf-8") and "Delete this instruction block" not in (PAPER / "checklist.tex").read_text(encoding="utf-8"),
        "neurips_2026_template_present": (PAPER / "neurips_2026.sty").is_file(),
        "no_internal_experiment_language": not any(
            phrase.lower() in normalized_text for phrase in forbidden_internal
        ),
        "no_internal_paths_in_reader_source": not any(
            phrase.lower() in normalized_text for phrase in forbidden_source_artifacts
        ),
        "story_spine_present": all(term in normalized_text for term in story_terms),
        "primary_numbers_present": all(number in text for number in exact_results),
        "experimental_coverage_present": "separate scenario pools for hypothesis formation" in normalized_text
        and "independent confirmation" in normalized_text,
        "rich_experiment_appendix": appendix_sections >= 10 and len(generated_tables) >= 10,
        "claim_boundary_explicit": all(
            phrase in normalized_text for phrase in blocked_claims
        ),
        "mechanism_boundary_explicit": "response-reconstruction error" in normalized_text
        and "intended-source argmax rate" in normalized_text
        and "not causal source control" in normalized_text,
        "main_figure_present": (PAPER / "figures" / "figure_source_routing.pdf").is_file(),
        "empirical_figure_present": (PAPER / "figures" / "figure_empirical_evidence.pdf").is_file(),
        "bibliography_present": (PAPER / "references.bib").is_file(),
        "human_scientific_argument_audit": human_audit.is_file()
        and "Status: human-paper-ready-with-author-check" in human_audit.read_text(encoding="utf-8"),
    }
    engineering_checks = {
        key: value for key, value in checks.items()
        if key != "human_scientific_argument_audit"
    }
    if not all(engineering_checks.values()):
        decision = "lp4fm2026_needs_engineering_revision"
    elif not checks["human_scientific_argument_audit"]:
        decision = "lp4fm2026_engineering_aligned_scientific_audit_pending"
    else:
        decision = "lp4fm2026_story_manuscript_aligned"
    artifact = {
        "decision": decision,
        "venue": "NeurIPS 2026 Workshop on Linguistic Principles for Foundation Models",
        "submission_track": "full_paper",
        "compiled_main_text_pages": main_text_pages,
        "references_start_page": references_page,
        "compiled_pages_including_references_and_appendix": pages,
        "appendix_sections": appendix_sections,
        "generated_experiment_tables": len(generated_tables),
        "checks": checks,
        "template_status": "neurips_2026_dblblindworkshop_template_loaded",
        "main_pdf": str(pdf.relative_to(ROOT)),
    }
    target = OUT / "manuscript_assembly_decision.json"
    target.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
