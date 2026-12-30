#!/usr/bin/env python3
"""
detect.py — PPS Tortured Phrase Detector (CLI)

Usage
-----
    python detect.py <path_to_pdf> [--dataset data/pps_tortured_phrases.csv] [--out outputs]

Outputs
-------
* a formatted report in the terminal
* outputs/<name>_highlighted.pdf   (yellow highlights + page-1 score banner)
* outputs/<name>_report.csv        (one row per occurrence, with the exact PPS entry)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from nlp_engine import DetectionReport, TorturedPhraseDetector
from pdf_highlighter import write_highlighted_pdf

HERE = Path(__file__).resolve().parent
DEFAULT_DATASET = Path("data/pps_tortured_phrases.csv")
LABEL_STYLE = {"Clean": "bold green", "Low": "bold green3", "Moderate": "bold yellow",
               "High/Suspicious": "bold red"}

console = Console()


def resolve(path: Path) -> Path:
    """Accept paths relative to the CWD or to this script's folder."""
    if path.exists():
        return path
    alt = HERE / path
    return alt if alt.exists() else path


def print_report(report: DetectionReport, elapsed: float) -> None:
    style = LABEL_STYLE.get(report.label, "bold")
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold cyan", justify="right")
    summary.add_column()
    summary.add_row("File", Path(report.pdf_path).name)
    summary.add_row("Pages", str(report.page_count))
    summary.add_row("Tortured Phrase Score", Text(f"{report.score:.3f} %  ({report.label})", style=style))
    summary.add_row("Total body word tokens", f"{report.body_word_tokens:,}")
    summary.add_row("Matched tortured tokens", f"{report.matched_tokens:,}")
    summary.add_row("Flagged occurrences", str(len(report.occurrences)))
    summary.add_row("Unique tortured phrases", str(report.unique_phrases))
    refs = (f"excluded from page {report.references_start[0]}, line {report.references_start[1]}"
            if report.references_start else "no References/Bibliography heading found")
    summary.add_row("References section", refs)
    summary.add_row("Line-break hyphens repaired", str(len(report.hyphen_repairs)))
    summary.add_row("Suppressed by PPS AND/NOT rules", str(report.suppressed_by_conditions))
    summary.add_row("Lexicon", f"{report.lexicon_entries:,} PPS fingerprints from "
                               f"{report.lexicon_papers:,} papers ({report.lexicon_skipped} unusable skipped)")
    summary.add_row("Runtime", f"{elapsed:.1f} s")
    console.print(Panel(summary, title="[bold]PPS Tortured Phrase Detection Report[/bold]",
                        subtitle="Formula: matched tortured tokens / body word tokens x 100",
                        border_style="cyan", expand=False))
    console.print(
        "[dim]Thresholds: Clean 0% | Low <0.5% | Moderate 0.5%–2.0% | High/Suspicious >2.0%[/dim]\n"
    )

    if not report.occurrences:
        console.print("[bold green]No PPS tortured phrases detected.[/bold green]")
        return

    table = Table(title="Detected tortured phrases (every row traces to an exact PPS dataset entry)",
                  box=box.SIMPLE_HEAVY, show_lines=True, header_style="bold magenta")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Page #", justify="center")
    table.add_column("Line", justify="center")
    table.add_column("Section", style="cyan", max_width=22)
    table.add_column("Tortured Phrase", style="bold red", max_width=26)
    table.add_column("Expected Term (PPS)", style="green", max_width=22)
    table.add_column("PPS Entry", style="dim", max_width=28)
    table.add_column("Surrounding Context", max_width=60)

    for n, occ in enumerate(report.occurrences, 1):
        ctx = Text(occ.context)
        ctx.stylize("bold black on yellow", *occ.context_span)
        phrase = occ.matched_text + ("" if occ.match_type == "exact" else f"\n[{occ.match_type}]")
        table.add_row(str(n), str(occ.page), str(occ.line_no), occ.section, phrase,
                      occ.expected or "—", occ.fingerprint, ctx)
    console.print(table)

    if report.hyphen_repairs:
        console.print("[dim]Hyphen repairs: " +
                      "; ".join(f"{a} → {b}" for a, b in report.hyphen_repairs[:10]) + "[/dim]")
    console.print("[dim]'—' in Expected Term = the PPS dataset gives no canonical term for that "
                  "fingerprint (nothing is invented).[/dim]")


def write_csv(report: DetectionReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{Path(report.pdf_path).stem}_report.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["page", "line", "section", "tortured_phrase_in_pdf", "pps_phrase",
                    "expected_term_pps", "pps_fingerprint_entry", "match_type", "tokens",
                    "pps_papers_listing_entry", "pps_example_doi", "context"])
        for o in report.occurrences:
            w.writerow([o.page, o.line_no, o.section, o.matched_text, o.phrase, o.expected,
                        o.fingerprint, o.match_type, o.token_count, o.pps_paper_count,
                        o.example_doi, o.context])
        w.writerow([])
        w.writerow(["score_percent", f"{report.score:.4f}"])
        w.writerow(["label", report.label])
        w.writerow(["body_word_tokens", report.body_word_tokens])
        w.writerow(["matched_tokens", report.matched_tokens])
        w.writerow(["occurrences", len(report.occurrences)])
        w.writerow(["unique_phrases", report.unique_phrases])
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Detect PPS tortured phrases in a research-paper PDF (deterministic, no LLMs).")
    ap.add_argument("pdf", type=Path, help="path to the PDF to screen")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                    help="PPS tortured-phrases CSV (default: data/pps_tortured_phrases.csv)")
    ap.add_argument("--out", type=Path, default=Path("outputs"), help="output folder (default: outputs)")
    args = ap.parse_args(argv)

    pdf = resolve(args.pdf)
    if not pdf.exists() or pdf.suffix.lower() != ".pdf":
        console.print(f"[bold red]PDF not found or not a .pdf file:[/bold red] {args.pdf}")
        return 2
    dataset = resolve(args.dataset)
    if not dataset.exists():
        console.print(f"[bold red]Dataset not found:[/bold red] {args.dataset}")
        return 2

    t0 = time.perf_counter()
    with console.status("[cyan]Loading PPS lexicon and spaCy matchers…"):
        detector = TorturedPhraseDetector(dataset)
    with console.status(f"[cyan]Screening {pdf.name}…"):
        report = detector.analyze(pdf)
        out_pdf = write_highlighted_pdf(report, args.out)
        out_csv = write_csv(report, args.out)
    print_report(report, time.perf_counter() - t0)
    console.print(f"\n[bold]Highlighted PDF:[/bold] {out_pdf}")
    console.print(f"[bold]CSV report:[/bold]      {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
