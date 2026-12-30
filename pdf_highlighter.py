"""
pdf_highlighter.py
==================
Writes an annotated copy of the input PDF:

* every detected tortured phrase is highlighted in yellow
  (located with ``page.search_for(..., quads=True)`` clipped to the exact word
  boxes recorded by the NLP engine, so only *that* occurrence is marked; if the
  text is split by a line-break hyphen the recorded word boxes are used directly);
* each highlight carries a pop-up note with the PPS fingerprint and expected term;
* a summary banner on page 1 shows the Tortured Phrase Score (%) and total flags.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from nlp_engine import DetectionReport, Occurrence

YELLOW = (1.0, 1.0, 0.0)
_TRIM = " .,;:!?()[]{}\"'\u201c\u201d\u2018\u2019-\u2010\u2011"
LABEL_COLOURS = {
    "Clean": (0.80, 0.95, 0.80),
    "Low": (0.90, 0.97, 0.75),
    "Moderate": (1.00, 0.90, 0.60),
    "High/Suspicious": (1.00, 0.72, 0.72),
}


def _quads_for_segment(page, words) -> list:
    """Find quads for one line-segment of a match."""
    rects = [fitz.Rect(w.rect) for w in words]
    clip = fitz.Rect(rects[0])
    for r in rects[1:]:
        clip |= r
    clip = clip + (-1.5, -1.5, 1.5, 1.5)
    seg_text = " ".join(w.text for w in words).rstrip("-‐‑")
    quads = page.search_for(seg_text, quads=True, clip=clip) if seg_text.strip() else []
    if quads:
        return quads
    return [r.quad for r in rects]   # fallback: exact word boxes from extraction


def _note(occ: Occurrence) -> str:
    expected = occ.expected or "— (no canonical term in PPS dataset)"
    return (
        f"Tortured phrase: {occ.matched_text}\n"
        f"Expected term (PPS): {expected}\n"
        f"PPS fingerprint: {occ.fingerprint}\n"
        f"Match type: {occ.match_type} | Section: {occ.section}"
    )


def _add_banner(page, report: DetectionReport) -> None:
    text = (
        f"PPS Tortured Phrase Screening  |  Score: {report.score:.2f}% ({report.label})  |  "
        f"Flags: {len(report.occurrences)}  |  Unique phrases: {report.unique_phrases}  |  "
        f"Body words: {report.body_word_tokens}"
    )
    width = page.rect.width
    rect = fitz.Rect(24, 6, width - 24, 26)
    annot = page.add_freetext_annot(
        rect, text, fontsize=8.5, fontname="helv", text_color=(0, 0, 0),
        fill_color=LABEL_COLOURS.get(report.label, (1, 0.9, 0.6)),
        border_width=0.6, align=fitz.TEXT_ALIGN_CENTER,
    )
    annot.set_info(title="PPS Tortured Phrase Detector", content=text)
    annot.update()


def write_highlighted_pdf(report: DetectionReport, out_dir: str | Path = "outputs") -> Path:
    src = Path(report.pdf_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{src.stem}_highlighted.pdf"

    doc = fitz.open(str(src))
    for occ in report.occurrences:
        segments: dict[tuple[int, int], list] = defaultdict(list)
        for wi in occ.word_indices:
            w = report.words[wi]
            segments[(w.page, w.line_no)].append(w)
        note = _note(occ)
        for (pno, _line), words in sorted(segments.items()):
            page = doc[pno]
            quads = _quads_for_segment(page, words)
            annot = page.add_highlight_annot(quads)
            annot.set_colors(stroke=YELLOW)
            annot.set_info(title="PPS Tortured Phrase", content=note)
            annot.update()

    if doc.page_count:
        _add_banner(doc[0], report)
    doc.save(str(out_path), garbage=3, deflate=True)
    doc.close()
    return out_path
