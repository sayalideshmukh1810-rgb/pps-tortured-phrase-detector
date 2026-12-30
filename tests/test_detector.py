"""End-to-end tests: each one writes a small PDF, screens it and checks the flags."""
from pathlib import Path

import pymupdf
import pytest

from nlp_engine import TorturedPhraseDetector, label_for_score
from pdf_highlighter import write_highlighted_pdf

ROOT = Path(__file__).resolve().parent.parent
RULES = """tortured_phrase,expected_term
counterfeit consciousness,artificial intelligence
irregular woodland,random forest
neural organization,neural network
profound learning AND deep learning,
highlight extraction NOT specular,
exactness accuracy~5,
"""


@pytest.fixture(scope="session")
def detector(tmp_path_factory):
    path = tmp_path_factory.mktemp("rules") / "rules.csv"
    path.write_text(RULES, encoding="utf-8")
    return TorturedPhraseDetector(path)


@pytest.fixture
def screen(detector, tmp_path):
    def _screen(*lines):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), list(lines), fontsize=11)
        path = tmp_path / "paper.pdf"
        doc.save(path)
        doc.close()
        return detector.analyze(path)
    return _screen


def phrases(report):
    return [o.matched_text.lower() for o in report.occurrences]


def test_exact_phrase_is_flagged_with_expected_term(screen):
    report = screen("We apply counterfeit consciousness to medical images.")
    assert phrases(report) == ["counterfeit consciousness"]
    assert report.occurrences[0].expected == "artificial intelligence"
    assert report.occurrences[0].page == 1


def test_matching_ignores_case(screen):
    assert len(screen("Counterfeit Consciousness is widely used.").occurrences) == 1


def test_plural_form_is_flagged(screen):
    assert phrases(screen("We train several neural organizations on the data.")) == ["neural organizations"]


def test_clean_paper_has_no_flags(screen):
    report = screen("We train a random forest and a neural network.", "Artificial intelligence is useful.")
    assert report.occurrences == []
    assert report.score == 0
    assert report.label == "Clean"


def test_words_apart_or_partial_words_are_not_flagged(screen):
    assert screen("The irregular shape of the woodland was mapped.").occurrences == []
    assert screen("Some irregular woodlanders live there.").occurrences == []


def test_and_rule_needs_the_companion_term(screen):
    assert screen("We use profound learning here.").occurrences == []
    assert phrases(screen("We use profound learning here.", "It extends deep learning.")) == ["profound learning"]


def test_not_rule_suppresses_the_flag(screen):
    assert phrases(screen("We perform highlight extraction first.")) == ["highlight extraction"]
    assert screen("We perform highlight extraction on specular regions.").occurrences == []


def test_proximity_rule(screen):
    assert len(screen("The exactness and the accuracy were high.").occurrences) == 1
    assert screen(
        "The exactness of this method was measured over many long runs",
        "with several different settings before we report accuracy.",
    ).occurrences == []


def test_references_are_excluded(screen):
    report = screen("We study image data.", "References", "[1] A survey of counterfeit consciousness.")
    assert report.occurrences == []
    assert report.references_start is not None


def test_phrase_split_by_a_line_break_hyphen(screen):
    report = screen("Many systems now use counterfeit con-", "sciousness for screening.")
    assert len(report.occurrences) == 1


@pytest.mark.parametrize("score, label", [
    (0, "Clean"), (0.49, "Low"), (0.5, "Moderate"), (2.0, "Moderate"), (2.01, "High/Suspicious"),
])
def test_score_labels(score, label):
    assert label_for_score(score) == label


def test_sample_paper_with_the_full_pps_dataset(tmp_path):
    detector = TorturedPhraseDetector(ROOT / "data" / "pps_tortured_phrases.csv")
    report = detector.analyze(ROOT / "input_pdfs" / "sample_paper.pdf")
    assert len(report.occurrences) == 28
    assert report.label == "High/Suspicious"

    out = write_highlighted_pdf(report, tmp_path)
    with pymupdf.open(out) as doc:
        highlights = [a for page in doc for a in page.annots() if a.type[1] == "Highlight"]
    assert len(highlights) >= 28
