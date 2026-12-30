"""Web screen for the detector. Run with: streamlit run app.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pymupdf
import streamlit as st

from detect import write_csv
from nlp_engine import TorturedPhraseDetector
from pdf_highlighter import write_highlighted_pdf

HERE = Path(__file__).resolve().parent
DATASET = HERE / "data" / "pps_tortured_phrases.csv"
SAMPLE = HERE / "input_pdfs" / "sample_paper.pdf"


@st.cache_resource(show_spinner="Loading the phrase rules…")
def get_detector() -> TorturedPhraseDetector:
    return TorturedPhraseDetector(DATASET)


@st.cache_data(show_spinner="Screening the paper…", max_entries=5)
def screen(name: str, data: bytes) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        pdf = Path(folder) / "paper.pdf"
        pdf.write_bytes(data)
        report = get_detector().analyze(pdf)
        highlighted = write_highlighted_pdf(report, folder)
        with pymupdf.open(highlighted) as doc:
            flagged_pages = sorted({o.page for o in report.occurrences}) or [1]
            previews = [(n, doc[n - 1].get_pixmap(dpi=110).tobytes("png")) for n in flagged_pages[:5]]
        return {
            "score": report.score,
            "label": report.label,
            "words": report.body_word_tokens,
            "rows": [
                {
                    "Page": o.page,
                    "Section": o.section,
                    "Phrase found": o.matched_text,
                    "Likely meant": o.expected or "—",
                    "Context": o.context,
                }
                for o in report.occurrences
            ],
            "previews": previews,
            "more_pages": max(0, len(flagged_pages) - 5),
            "pdf": highlighted.read_bytes(),
            "csv": write_csv(report, Path(folder)).read_bytes(),
        }


st.set_page_config(page_title="Tortured Phrase Detector", layout="wide")
st.title("Tortured Phrase Detector")
st.write(
    "Finds odd rewordings of standard terms in research papers, such as “counterfeit consciousness” "
    "for “artificial intelligence”. They can be a sign of automated paraphrasing."
)

upload = st.file_uploader("Research paper (PDF)", type="pdf")
if st.button("Use the sample paper"):
    st.session_state["sample"] = True
if upload:
    st.session_state["sample"] = False
    name, data = upload.name, upload.getvalue()
elif st.session_state.get("sample"):
    name, data = SAMPLE.name, SAMPLE.read_bytes()
else:
    st.stop()

try:
    result = screen(name, data)
except Exception:
    st.error("This PDF couldn't be read. It may be damaged or password-protected.")
    st.stop()

if result["words"] == 0:
    st.warning("No text found. This looks like a scanned PDF, which the detector can't read.")
    st.stop()

st.subheader(name)
score, flags, words = st.columns(3)
score.metric("Tortured phrase score", f"{result['score']:.2f}%")
flags.metric("Phrases flagged", len(result["rows"]))
words.metric("Words checked", f"{result['words']:,}")

if not result["rows"]:
    st.success("No tortured phrases found.")
    st.stop()

st.write(f"Rating: **{result['label']}**. A flag is a prompt to read the passage, not proof of misconduct.")

stem = Path(name).stem
left, right, _ = st.columns([1, 1, 2])
left.download_button("Download highlighted PDF", result["pdf"], f"{stem}_highlighted.pdf", "application/pdf")
right.download_button("Download CSV report", result["csv"], f"{stem}_report.csv", "text/csv")

table, pages = st.tabs(["Flagged phrases", "Highlighted pages"])
table.dataframe(pd.DataFrame(result["rows"]), hide_index=True, width="stretch")
for number, image in result["previews"]:
    pages.image(image, caption=f"Page {number}", width=760)
if result["more_pages"]:
    pages.write(f"{result['more_pages']} more flagged pages are in the highlighted PDF.")
