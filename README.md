# Tortured Phrase Detector

![tests](https://github.com/sayalideshmukh1810-rgb/pps-tortured-phrase-detector/actions/workflows/tests.yml/badge.svg)

Screens research-paper PDFs for *tortured phrases*: odd rewordings of standard terms, such as
"counterfeit consciousness" for *artificial intelligence* or "irregular woodland" for *random forest*.
They can be a sign that text was run through an automatic paraphraser.

It checks each paper against 7,745 rules from the Problematic Paper Screener (PPS) dataset, then produces a
score, a highlighted PDF and a CSV report. It is **fully deterministic**: no LLMs, no embeddings and no web
calls, so every flag traces back to an exact dataset entry.

![Results for the sample paper](docs/results.png)

<details>
<summary>What the highlighted PDF looks like</summary>

![Highlighted page](docs/highlighted_page.png)

</details>

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/sayalideshmukh1810-rgb/pps-tortured-phrase-detector.git
cd pps-tortured-phrase-detector
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm

streamlit run app.py                              # web screen
python detect.py input_pdfs/sample_paper.pdf      # or the command line
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover exact, plural and case-insensitive matches, the AND / NOT / proximity rules, false positives on
clean text, References exclusion, line-break hyphens, and the full dataset on the sample paper.

## Limitations

- It only finds phrases that are in the PPS dataset, so a "Clean" result doesn't prove a paper is genuine.
- A flag is a prompt for a person to read the passage, not proof of misconduct.
- Scanned PDFs without a text layer can't be read.

---

## Project layout

```
pps-tortured-phrase-detector/
├── app.py                        # Streamlit web screen
├── detect.py                     # CLI entry point (terminal report + outputs)
├── nlp_engine.py                 # PDF parsing, sections, hyphen repair, spaCy matching, scoring
├── pdf_highlighter.py            # PyMuPDF search_for(quads=True) + yellow highlights + page-1 banner
├── data/pps_tortured_phrases.csv # PPS export, unchanged
├── input_pdfs/sample_paper.pdf   # 2-page demo paper with 28 embedded PPS tortured phrases
├── tests/test_detector.py        # end-to-end tests on generated PDFs
├── requirements.txt
└── README.md
```

---

## Command line

```bash
python detect.py <path_to_pdf>
python detect.py <path_to_pdf> --dataset data/pps_tortured_phrases.csv --out outputs
```

### Outputs

| Output | Description |
|---|---|
| Terminal | Score (%), integrity label, word counts, then a table of every occurrence: Page #, Line, Section, Tortured Phrase, Expected Term (PPS), PPS Entry, Surrounding Context |
| `outputs/<name>_highlighted.pdf` | Copy of the PDF with every match highlighted in yellow (hover a highlight to see its PPS entry) and a summary banner on page 1 |
| `outputs/<name>_report.csv` | One row per occurrence, including the PPS fingerprint, how many PPS papers list it, and an example DOI |

---

## How it works

1. **Lexicon.** It loads the PPS export: the `Tortured Phrases` column, with entries separated by ` • `. The export has 27,830 papers and about 7,745 unique fingerprints. Each fingerprint is parsed **exactly as PPS writes it**:
   * `irregular woodland`: an exact phrase.
   * `profound learning AND deep learning`: flagged only if the paper also contains *deep learning* (a PPS document-level condition).
   * `highlight extraction NOT specular`: suppressed if the paper mentions *specular*.
   * `exactness accuracy~5`: PPS proximity. All the words must appear within *(number of words + 5)* tokens of each other.
   * `approval information AND (validation test OR validation dataset)`: OR groups are supported.
   * A sanity guard skips only single-word stop-word entries (the stray PPS entry `in`), because they would flag every sentence.
2. **PDF parsing (PyMuPDF).** The PDF is read with `rawdict`, so every word keeps its page, its line number on the page and its exact bounding box. Section headings (Abstract, 1. Introduction, 2. Methodology, …) are found with heading patterns plus font size and weight. **Everything from the `References` / `Bibliography` heading onward is excluded**, so cited titles are never flagged.
3. **Hyphen repair.** A word that ends a line with a hyphen is rejoined with the start of the next line:
   * syllable splits (`stock-↵piling`) become `stockpiling` when the joined word exists in the paper or in the lexicon;
   * otherwise the hyphen is kept (`counterfeit-↵consciousness` becomes `counterfeit-consciousness`). During matching, hyphens and spaces are treated alike, so this matches *counterfeit consciousness*.

   Every character of the repaired text still maps back to its PDF word, so the highlights land on the original coordinates.
4. **Matching (spaCy `en_core_web_sm`).**
   * `PhraseMatcher(attr="LOWER")`: case-insensitive exact token match.
   * `PhraseMatcher(attr="LEMMA")`: catches inflections (`neural organizations` matches `neural organization`). It only accepts **noun** inflections, so a verb change such as *preparing → prepared* never creates a false hit.
   * Matching works on whole tokens, so word boundaries are strict and a phrase never matches inside a longer word.
   * When matches overlap, the longest one wins and each token is counted once.
5. **Scoring.**

   `Tortured Phrase Score (%) = matched tortured-phrase tokens / body word tokens × 100`

   Body word tokens are the spaCy tokens before References, excluding punctuation and whitespace.

   | Label | Score |
   |---|---|
   | Clean | 0 % |
   | Low | < 0.5 % |
   | Moderate | 0.5 % – 2.0 % |
   | High/Suspicious | > 2.0 % |

### About the "Expected Term" column

The PPS export does **not** have a canonical-term column. The tool therefore shows an expected term **only when
the dataset itself supplies one**: the companion term in a PPS `AND` condition, e.g.
`profound learning AND deep learning` gives **deep learning**. For all other entries it prints `—`.
Nothing is guessed or generated.

### Swapping the dataset

Replace `data/pps_tortured_phrases.csv` with a newer PPS export (same `Tortured Phrases` column), or pass
`--dataset path/to/file.csv`. A simple two-column CSV also works:

```csv
tortured_phrase,expected_term
counterfeit consciousness,artificial intelligence
```

## Data source

Phrase rules come from the [Problematic Paper Screener](https://www.irit.fr/~Guillaume.Cabanac/problematic-paper-screener),
created by Guillaume Cabanac, Cyril Labbé and Alexander Magazinov.
