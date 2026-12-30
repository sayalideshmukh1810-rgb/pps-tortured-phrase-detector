"""
nlp_engine.py
=============
Deterministic, zero-hallucination tortured-phrase detection engine.

Pipeline
--------
1. Lexicon   : load the Problematic Paper Screener (PPS) export and parse every
               fingerprint query (AND / OR / NOT / ~N proximity) exactly as written.
2. PDF parse : PyMuPDF "rawdict" extraction -> lines -> words with exact coordinates,
               page line numbers, section headings, References/Bibliography cut-off.
3. Cleaning  : line-break hyphen repair + length-preserving normalisation so every
               character in the analysed text maps back to a PDF word (and its bbox).
4. Matching  : spaCy PhraseMatcher (attr="LOWER") + a second PhraseMatcher
               (attr="LEMMA") restricted to noun inflections, plus PPS ~N proximity.
               Token-level matching => strict word boundaries, no substring hits.
5. Filtering : PPS document-level conditions (AND x / NOT y) are enforced, then
               overlapping matches are resolved (longest wins).
6. Scoring   : Score % = matched tortured tokens / body word tokens * 100.

Every reported occurrence carries the exact raw PPS fingerprint string it came from.
Nothing is generated, inferred or looked up outside the supplied dataset.
"""
from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

try:  # PyMuPDF >= 1.24 exposes "pymupdf"; "fitz" is the legacy alias.
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

import spacy
from spacy.matcher import PhraseMatcher

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SPACY_MODEL = "en_core_web_sm"

# Length-preserving character normalisation (1 char -> 1 char), so offsets in the
# analysed string still map 1:1 onto PDF words.
_DASHES = "-‐‑‒–—―−­"
_MATCH_TRANSLATION = str.maketrans(
    {
        **{d: " " for d in _DASHES},      # hyphenated compounds == spaced words
        "‘": "'", "’": "'", "“": '"', "”": '"',
        " ": " ", "\t": " ",
    }
)
_QUOTE_CHARS = "\"“”„‟"

NOMINAL_TAGS = {"NN", "NNS", "NNP", "NNPS"}

_KNOWN_HEADINGS = (
    r"abstract|keywords?|index terms|introduction|background|related works?|"
    r"literature (?:review|survey)|preliminaries|problem (?:statement|formulation)|"
    r"methodology|methods?|materials and methods|research methodology|"
    r"proposed (?:method|methodology|system|model|approach|framework|work)|"
    r"system (?:model|architecture|design)|experimental (?:setup|results|evaluation|analysis)|"
    r"experiments?|implementation|results?(?: and discussions?)?|discussions?|evaluation|"
    r"performance (?:analysis|evaluation)|analysis|case study|"
    r"conclusions?(?: and future (?:work|scope|directions?))?|future (?:work|scope)|"
    r"limitations|acknowledge?ments?|appendix(?: [a-z0-9]+)?|"
    r"references|bibliography|works cited|literature cited|reference list"
)
_NUM_PREFIX = r"(?:(?:\d+(?:\.\d+)*|[IVXLC]+|[A-H])[.):]?\s+)?"
HEADING_KNOWN_RE = re.compile(rf"^{_NUM_PREFIX}({_KNOWN_HEADINGS})\s*[:.\-–—]?\s*$", re.I)
HEADING_NUMBERED_RE = re.compile(
    r"^(?:\d+(?:\.\d+){0,3}\.?|[IVX]{1,6}\.)\s+[A-Z][\w ,:&()/'\-–]{1,90}$"
)
INLINE_ABSTRACT_RE = re.compile(r"^(abstract|summary)\s*[:.\-–—]\s*\S", re.I)
REFERENCES_RE = re.compile(
    r"^(?:(?:\d+|[IVXLC]+)[.)]?\s+)?(references|bibliography|works cited|literature cited|reference list)\s*[:.]?\s*$",
    re.I,
)

def label_for_score(score: float) -> str:
    """Clean: 0% | Low: <0.5% | Moderate: 0.5%-2.0% | High/Suspicious: >2.0%."""
    if score <= 0.0:
        return "Clean"
    if score < 0.5:
        return "Low"
    if score <= 2.0:
        return "Moderate"
    return "High/Suspicious"


def normalize_for_match(text: str) -> str:
    """Length-preserving normalisation used for matching (hyphens -> spaces)."""
    return text.translate(_MATCH_TRANSLATION)


def safe_lower(text: str) -> str:
    """Lower-case without ever changing string length (keeps offsets valid)."""
    out = text.lower()
    if len(out) == len(text):
        return out
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


# --------------------------------------------------------------------------- #
# 1. Lexicon (PPS dataset)
# --------------------------------------------------------------------------- #
@dataclass
class Fingerprint:
    """One exact entry of the PPS dataset, parsed into its query components."""

    raw: str                                  # verbatim PPS entry (provenance)
    phrase: str                               # primary tortured phrase
    proximity: int | None                     # PPS "~N" slop, None = exact phrase
    required: tuple[tuple[str, ...], ...]     # AND groups (each group = OR alternatives)
    excluded: tuple[str, ...]                 # NOT phrases
    expected: str                             # canonical term *as given by the dataset*
    paper_count: int = 0                      # PPS papers listing this fingerprint
    example_doi: str = ""

    @property
    def key(self) -> tuple[str, int | None]:
        return (normalize_for_match(safe_lower(self.phrase)).strip(), self.proximity)


_PROX_RE = re.compile(r"\s*~\s*(\d+)\s*$")


def _clean_clause(text: str) -> str:
    text = text.strip()
    for ch in _QUOTE_CHARS:
        text = text.replace(ch, "")
    text = _PROX_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_fingerprint(raw: str, expected_override: str = "") -> Fingerprint | None:
    """Parse a PPS fingerprint query such as
    'highlight extraction NOT specular', 'exactness accuracy~5',
    'approval information AND (validation test OR validation dataset)'."""
    text = raw.strip()
    for ch in _QUOTE_CHARS:
        text = text.replace(ch, "")
    if not text:
        return None

    and_parts = re.split(r"\s+AND\s+", text)
    primary_part, condition_parts = and_parts[0], and_parts[1:]

    not_split = re.split(r"\s+NOT\s+", primary_part)
    primary, excluded = not_split[0], list(not_split[1:])

    required: list[tuple[str, ...]] = []
    for part in condition_parts:
        sub = re.split(r"\s+NOT\s+", part)
        excluded.extend(sub[1:])
        group = sub[0].strip()
        if group.startswith("(") and group.endswith(")"):
            group = group[1:-1]
        alts = tuple(a for a in (_clean_clause(x) for x in re.split(r"\s+OR\s+", group)) if a)
        if alts:
            required.append(alts)

    prox_match = _PROX_RE.search(primary)
    proximity = int(prox_match.group(1)) if prox_match else None
    phrase = _clean_clause(primary)
    excluded_clean = tuple(e for e in (_clean_clause(x) for x in excluded) if e)

    if expected_override:
        expected = expected_override.strip()
    elif required:
        expected = "; ".join(" OR ".join(g) for g in required)
    else:
        expected = ""

    if not phrase:
        return None
    return Fingerprint(raw.strip(), phrase, proximity, tuple(required), excluded_clean, expected)


@dataclass
class Lexicon:
    fingerprints: list[Fingerprint]
    by_key: dict[tuple[str, int | None], list[Fingerprint]]
    skipped: list[str]                        # entries rejected by the sanity guard
    source: str
    papers_in_dataset: int

    @property
    def vocabulary(self) -> set[str]:
        vocab: set[str] = set()
        for (phrase, _), _fps in self.by_key.items():
            vocab.update(re.findall(r"[a-z0-9]+", phrase))
        return vocab


def load_lexicon(csv_path: str | Path, nlp) -> Lexicon:
    """Load either
    * the PPS export (column 'Tortured Phrases', entries separated by ' • '), or
    * a simple two-column file with 'tortured_phrase' [, 'expected_term'].
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    counts: Counter[str] = Counter()
    first_doi: dict[str, str] = {}
    expected_col: dict[str, str] = {}
    n_rows = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}
        if "tortured phrases" in cols:
            col = cols["tortured phrases"]
            doi_col = cols.get("doi")
            for row in reader:
                n_rows += 1
                cell = row.get(col) or ""
                for entry in {e.strip() for e in cell.split("•")}:
                    if entry:
                        counts[entry] += 1
                        if doi_col and entry not in first_doi:
                            first_doi[entry] = (row.get(doi_col) or "").strip()
        elif "tortured_phrase" in cols:
            col = cols["tortured_phrase"]
            exp_c = cols.get("expected_term")
            for row in reader:
                n_rows += 1
                entry = (row.get(col) or "").strip()
                if entry:
                    counts[entry] += 1
                    if exp_c:
                        expected_col[entry] = (row.get(exp_c) or "").strip()
        else:
            raise ValueError(
                f"{csv_path.name}: expected a 'Tortured Phrases' column (PPS export) "
                f"or a 'tortured_phrase' column. Found: {reader.fieldnames}"
            )

    stop_words = nlp.Defaults.stop_words
    fingerprints: list[Fingerprint] = []
    skipped: list[str] = []
    for raw, n in counts.items():
        fp = parse_fingerprint(raw, expected_col.get(raw, ""))
        if fp is None:
            skipped.append(raw)
            continue
        words = re.findall(r"[A-Za-z0-9]+", fp.phrase)
        # Sanity guard: a single-word fingerprint that is a stop-word (e.g. the stray
        # entry 'in') or < 3 characters would flag ordinary prose everywhere.
        if (not words or len("".join(words)) < 3
                or (len(words) == 1 and words[0].lower() in stop_words)):
            skipped.append(raw)
            continue
        fp.paper_count = n
        fp.example_doi = first_doi.get(raw, "")
        fingerprints.append(fp)

    by_key: dict[tuple[str, int | None], list[Fingerprint]] = defaultdict(list)
    for fp in fingerprints:
        by_key[fp.key].append(fp)
    for fps in by_key.values():
        fps.sort(key=lambda f: -f.paper_count)

    return Lexicon(fingerprints, dict(by_key), skipped, str(csv_path), n_rows)


# --------------------------------------------------------------------------- #
# 2. PDF parsing (words, lines, sections, references cut-off)
# --------------------------------------------------------------------------- #
@dataclass
class PdfWord:
    page: int                 # 0-based page index
    line_no: int              # 1-based line number on the page
    text: str
    rect: tuple[float, float, float, float]
    line_id: int              # global line index
    block_id: int             # global block index
    section: str = ""
    in_body: bool = True


@dataclass
class PdfLine:
    page: int
    line_no: int
    block_id: int
    text: str
    size: float
    bold: bool
    words: list[int] = field(default_factory=list)   # indices into word list
    is_heading: bool = False


@dataclass
class ParsedPdf:
    path: str
    page_count: int
    words: list[PdfWord]
    lines: list[PdfLine]
    sections: list[tuple[int, str]]            # (page 1-based, heading)
    references_start: tuple[int, int] | None   # (page 1-based, line_no)


def _is_bold(span: dict) -> bool:
    return bool(span.get("flags", 0) & 16) or "bold" in span.get("font", "").lower()


def extract_pdf(pdf_path: str | Path) -> ParsedPdf:
    doc = fitz.open(str(pdf_path))
    words: list[PdfWord] = []
    lines: list[PdfLine] = []
    block_id = -1
    size_counter: Counter[float] = Counter()

    for pno, page in enumerate(doc):
        raw = page.get_text("rawdict")
        line_no = 0
        for block in raw.get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            block_id += 1
            for line in block.get("lines", []):
                chars: list[tuple[str, tuple]] = []
                bold_chars = 0
                max_size = 0.0
                for span in line.get("spans", []):
                    span_bold = _is_bold(span)
                    for ch in span.get("chars", []):
                        c = ch.get("c", "")
                        chars.append((c, tuple(ch["bbox"])))
                        if not c.isspace():
                            size_counter[round(span.get("size", 0) * 2) / 2] += 1
                            bold_chars += span_bold
                    max_size = max(max_size, span.get("size", 0))
                line_text = "".join(c for c, _ in chars)
                if not line_text.strip():
                    continue
                line_no += 1
                pl = PdfLine(pno, line_no, block_id, line_text.strip(), max_size,
                             bold_chars >= 0.6 * max(1, sum(not c.isspace() for c, _ in chars)))
                # split into words, keeping char bboxes
                cur: list[tuple[str, tuple]] = []
                for c, bb in chars + [(" ", (0, 0, 0, 0))]:
                    if c.isspace():
                        if cur:
                            text = unicodedata.normalize("NFKC", "".join(x for x, _ in cur))
                            x0 = min(b[0] for _, b in cur); y0 = min(b[1] for _, b in cur)
                            x1 = max(b[2] for _, b in cur); y1 = max(b[3] for _, b in cur)
                            pl.words.append(len(words))
                            words.append(PdfWord(pno, line_no, text, (x0, y0, x1, y1),
                                                 len(lines), block_id))
                            cur = []
                    else:
                        cur.append((c, bb))
                if pl.words:
                    lines.append(pl)

    body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0

    # --- section tracking & references cut-off ---------------------------
    section = "Front Matter (Title/Authors)"
    sections: list[tuple[int, str]] = []
    refs_start: tuple[int, int] | None = None
    in_refs = False
    for line in lines:
        text = re.sub(r"\s+", " ", line.text).strip()
        n_words = len(text.split())
        if not in_refs and REFERENCES_RE.match(text):
            in_refs = True
            refs_start = (line.page + 1, line.line_no)
            line.is_heading = True
            section = text
            sections.append((line.page + 1, text))
        elif not in_refs:
            emphasised = line.bold or line.size >= body_size + 0.8
            if n_words <= 12 and HEADING_KNOWN_RE.match(text):
                line.is_heading = True
            elif (n_words <= 12 and emphasised and HEADING_NUMBERED_RE.match(text)
                  and not text.endswith(".")):
                line.is_heading = True
            if line.is_heading:
                section = text.rstrip(":.—–- ")
                sections.append((line.page + 1, section))
            elif INLINE_ABSTRACT_RE.match(text) and section.startswith("Front Matter"):
                section = "Abstract"
                sections.append((line.page + 1, section))
        for wi in line.words:
            words[wi].section = section
            words[wi].in_body = not in_refs

    page_count = doc.page_count
    doc.close()
    return ParsedPdf(str(pdf_path), page_count, words, lines, sections, refs_start)


# --------------------------------------------------------------------------- #
# 3. Text assembly with hyphen repair + char -> word mapping
# --------------------------------------------------------------------------- #
@dataclass
class AssembledText:
    raw: str              # repaired text, original characters
    norm: str             # length-preserving normalised + lower-cased (for matching)
    owner: list[int]      # owner[i] = word index for char i (-1 = separator)
    repairs: list[tuple[str, str]]   # (original split, repaired form)


_WORDISH = re.compile(r"[A-Za-z0-9]+")


def assemble_text(parsed: ParsedPdf, body_only: bool, lexicon_vocab: set[str]) -> AssembledText:
    words = parsed.words
    idxs = [i for i, w in enumerate(words) if (w.in_body or not body_only)]
    # vocabulary of the document itself (used to decide syllable vs compound hyphens)
    doc_vocab = {m.lower() for w in words for m in _WORDISH.findall(w.text)}

    pieces: list[str] = []
    owner: list[int] = []
    repairs: list[tuple[str, str]] = []

    def emit(text: str, who: int) -> None:
        pieces.append(text)
        owner.extend([who] * len(text))

    skip_sep = False
    prev: int | None = None
    for pos, wi in enumerate(idxs):
        w = words[wi]
        if prev is not None and not skip_sep:
            pw = words[prev]
            new_block = (w.block_id != pw.block_id
                         or parsed.lines[w.line_id].is_heading
                         or parsed.lines[pw.line_id].is_heading)
            emit("\n" if new_block else " ", -1)
        skip_sep = False
        text = w.text
        nxt = idxs[pos + 1] if pos + 1 < len(idxs) else None
        line_words = parsed.lines[w.line_id].words
        is_line_end = line_words and line_words[-1] == wi
        if (nxt is not None and is_line_end and len(text) > 1 and text[-1] in _DASHES
                and text[-2].isalpha() and words[nxt].block_id == w.block_id
                and words[nxt].line_id != w.line_id and words[nxt].text[:1].isalpha()):
            left = text[:-1]
            right_word = _WORDISH.match(words[nxt].text)
            left_word = _WORDISH.findall(left)
            joined = ((left_word[-1] if left_word else "") + (right_word.group(0) if right_word else "")).lower()
            if joined in doc_vocab or joined in lexicon_vocab:
                emit(left, wi)                    # syllable hyphenation: "stock-|piling" -> "stockpiling"
                repairs.append((f"{text}↵{words[nxt].text}", left + words[nxt].text))
            else:
                emit(text, wi)                    # compound: "counterfeit-|consciousness"
                repairs.append((f"{text}↵{words[nxt].text}", text + words[nxt].text))
            skip_sep = True                       # glue the next word directly
        else:
            emit(text, wi)
        prev = wi

    raw = "".join(pieces)
    norm = safe_lower(normalize_for_match(raw))
    assert len(norm) == len(raw) == len(owner)
    return AssembledText(raw, norm, owner, repairs)


# --------------------------------------------------------------------------- #
# 4. Matching
# --------------------------------------------------------------------------- #
@dataclass
class Occurrence:
    page: int                      # 1-based
    line_no: int
    section: str
    matched_text: str              # text as it appears in the PDF (after hyphen repair)
    phrase: str                    # PPS primary phrase
    expected: str                  # from dataset only ("" if dataset has none)
    fingerprint: str               # exact raw PPS entry
    match_type: str                # exact | inflection | proximity
    token_count: int
    context: str
    context_span: tuple[int, int]  # phrase position inside context
    pps_paper_count: int
    example_doi: str
    word_indices: list[int]


@dataclass
class DetectionReport:
    pdf_path: str
    page_count: int
    body_word_tokens: int
    matched_tokens: int
    score: float
    label: str
    occurrences: list[Occurrence]
    sections: list[tuple[int, str]]
    references_start: tuple[int, int] | None
    hyphen_repairs: list[tuple[str, str]]
    suppressed_by_conditions: int
    lexicon_entries: int
    lexicon_skipped: int
    lexicon_papers: int
    words: list[PdfWord]

    @property
    def unique_phrases(self) -> int:
        return len({o.phrase.lower() for o in self.occurrences})


class TorturedPhraseDetector:
    """Builds the spaCy matchers once and analyses any number of PDFs."""

    def __init__(self, dataset_path: str | Path, model: str = SPACY_MODEL):
        try:
            self.nlp = spacy.load(model, disable=["ner", "parser"])
        except OSError as exc:  # pragma: no cover
            raise SystemExit(
                f"spaCy model '{model}' is not installed. Run:\n"
                f"    python -m spacy download {model}"
            ) from exc
        self.nlp.max_length = 5_000_000
        self.lexicon = load_lexicon(dataset_path, self.nlp)
        self._build_matchers()

    # -- matcher construction --------------------------------------------
    def _build_matchers(self) -> None:
        self.lower_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.lemma_matcher = PhraseMatcher(self.nlp.vocab, attr="LEMMA")
        self.key_ids: dict[str, tuple[str, int | None]] = {}
        self.pattern_tags: dict[str, list[tuple[str, str, str]]] = {}
        self.proximity_keys: list[tuple[str, int | None]] = []

        exact_keys = [k for k in self.lexicon.by_key if k[1] is None]
        self.proximity_keys = [k for k in self.lexicon.by_key if k[1] is not None]

        texts = [k[0] for k in exact_keys]
        for key, pdoc in zip(exact_keys, self.nlp.pipe(texts, batch_size=512)):
            kid = f"K{len(self.key_ids)}"
            self.key_ids[kid] = key
            self.lower_matcher.add(kid, [self.nlp.make_doc(key[0])])
            self.lemma_matcher.add(kid, [pdoc])
            self.pattern_tags[kid] = [(t.lower_, t.lemma_.lower(), t.tag_) for t in pdoc]

    # -- condition evaluation (PPS AND / NOT are document-level) ----------
    @staticmethod
    def _phrase_regex(phrase: str) -> re.Pattern:
        toks = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", safe_lower(normalize_for_match(phrase)))
        body = r"\s*".join(re.escape(t) if not t.isalnum() else re.escape(t) for t in toks)
        return re.compile(rf"(?<![a-z0-9]){body}(?:s|es)?(?![a-z0-9])")

    def _active_fingerprints(self, key, full_norm: str, cache: dict) -> list[Fingerprint]:
        def present(p: str) -> bool:
            if p not in cache:
                cache[p] = bool(self._phrase_regex(p).search(full_norm))
            return cache[p]

        active = []
        for fp in self.lexicon.by_key[key]:
            if any(present(x) for x in fp.excluded):
                continue
            if all(any(present(alt) for alt in group) for group in fp.required):
                active.append(fp)
        return active

    # -- main entry point --------------------------------------------------
    def analyze(self, pdf_path: str | Path) -> DetectionReport:
        parsed = extract_pdf(pdf_path)
        vocab = self.lexicon.vocabulary
        body = assemble_text(parsed, body_only=True, lexicon_vocab=vocab)
        full = assemble_text(parsed, body_only=False, lexicon_vocab=vocab)

        doc = self.nlp(body.norm)
        word_tokens = [t for t in doc if not (t.is_punct or t.is_space)]
        total_tokens = len(word_tokens)

        # candidate = (token index set, key, match_type)
        candidates: list[tuple[frozenset[int], tuple, str]] = []
        seen: set[tuple[int, int, str]] = set()

        strings = self.nlp.vocab.strings
        for match_id, start, end in self.lower_matcher(doc):
            kid = strings[match_id]
            span_text = doc[start:end].text
            if "\n" in span_text:
                continue
            seen.add((start, end, kid))
            candidates.append((frozenset(range(start, end)), self.key_ids[kid], "exact"))

        for match_id, start, end in self.lemma_matcher(doc):
            kid = strings[match_id]
            if (start, end, kid) in seen or "\n" in doc[start:end].text:
                continue
            ptoks = self.pattern_tags[kid]
            if len(ptoks) != end - start:
                continue
            ok = True
            for tok, (plower, plemma, ptag) in zip(doc[start:end], ptoks):
                if tok.lower_ == plower:
                    continue
                # only accept *nominal* inflection (plural / singular), never verb
                # re-conjugation such as "preparing" -> "prepared".
                if not (tok.lemma_.lower() == plemma and tok.tag_ in NOMINAL_TAGS
                        and ptag in NOMINAL_TAGS):
                    ok = False
                    break
            if ok:
                candidates.append((frozenset(range(start, end)), self.key_ids[kid], "inflection"))

        candidates.extend(self._proximity_candidates(doc))

        # PPS AND / NOT conditions (checked against the full document text)
        cond_cache: dict[str, bool] = {}
        active_cache: dict[tuple, list[Fingerprint]] = {}
        valid = []
        suppressed = 0
        for toks, key, mtype in candidates:
            if key not in active_cache:
                active_cache[key] = self._active_fingerprints(key, full.norm, cond_cache)
            if active_cache[key]:
                valid.append((toks, key, mtype))
            else:
                suppressed += 1

        # overlap resolution: longest match wins, then earliest
        valid.sort(key=lambda c: (-len(c[0]), min(c[0]), c[2] != "exact"))
        taken: set[int] = set()
        selected = []
        for toks, key, mtype in valid:
            if toks & taken:
                continue
            taken |= toks
            selected.append((toks, key, mtype))
        selected.sort(key=lambda c: min(c[0]))

        occurrences = [self._make_occurrence(doc, body, parsed, toks, active_cache[key][0], mtype)
                       for toks, key, mtype in selected]
        matched_tokens = sum(
            1 for toks, _, _ in selected for i in toks if not (doc[i].is_punct or doc[i].is_space)
        )
        score = (matched_tokens / total_tokens * 100.0) if total_tokens else 0.0

        return DetectionReport(
            pdf_path=str(pdf_path),
            page_count=parsed.page_count,
            body_word_tokens=total_tokens,
            matched_tokens=matched_tokens,
            score=score,
            label=label_for_score(score),
            occurrences=occurrences,
            sections=parsed.sections,
            references_start=parsed.references_start,
            hyphen_repairs=body.repairs,
            suppressed_by_conditions=suppressed,
            lexicon_entries=len(self.lexicon.fingerprints),
            lexicon_skipped=len(self.lexicon.skipped),
            lexicon_papers=self.lexicon.papers_in_dataset,
            words=parsed.words,
        )

    # -- PPS "~N" proximity fingerprints ----------------------------------
    def _proximity_candidates(self, doc):
        out = []
        # tokens that carry words, in order, broken into runs at block boundaries
        runs: list[list[int]] = [[]]
        for t in doc:
            if t.is_space and "\n" in t.text:
                runs.append([])
            elif not (t.is_punct or t.is_space):
                runs[-1].append(t.i)
        for key in self.proximity_keys:
            terms = re.findall(r"[a-z0-9]+", key[0])
            if not terms:
                continue
            window = len(terms) + (key[1] or 0)
            term_set = set(terms)
            for run in runs:
                used: set[int] = set()
                for pos, ti in enumerate(run):
                    if ti in used or self._term_of(doc[ti], term_set) is None:
                        continue
                    found: dict[str, int] = {}
                    for tj in run[pos:pos + window]:
                        term = self._term_of(doc[tj], term_set)
                        if term and term not in found:
                            found[term] = tj
                    if len(found) == len(term_set):
                        idx = frozenset(found.values())
                        used |= idx
                        out.append((idx, key, "proximity"))
        return out

    @staticmethod
    def _term_of(tok, term_set: set[str]) -> str | None:
        if tok.lower_ in term_set:
            return tok.lower_
        if tok.tag_ in NOMINAL_TAGS and tok.lemma_.lower() in term_set:
            return tok.lemma_.lower()
        return None

    # -- occurrence record ----------------------------------------------
    def _make_occurrence(self, doc, body: AssembledText, parsed: ParsedPdf,
                         toks: frozenset[int], fp: Fingerprint, mtype: str) -> Occurrence:
        ordered = sorted(toks)
        c0, c1 = doc[ordered[0]].idx, doc[ordered[-1]].idx + len(doc[ordered[-1]].text)
        word_idx: list[int] = []
        for i in ordered:
            t = doc[i]
            for c in range(t.idx, t.idx + len(t.text)):
                w = body.owner[c]
                if w >= 0 and w not in word_idx:
                    word_idx.append(w)
        first = parsed.words[word_idx[0]]
        matched_text = " ".join(body.raw[doc[i].idx: doc[i].idx + len(doc[i].text)] for i in ordered) \
            if mtype == "proximity" else body.raw[c0:c1]

        # context: +/- ~70 chars, snapped to word boundaries
        lo, hi = max(0, c0 - 70), min(len(body.raw), c1 + 70)
        while lo > 0 and not body.raw[lo - 1].isspace():
            lo -= 1
        while hi < len(body.raw) and not body.raw[hi].isspace():
            hi += 1
        prefix = ("…" if lo > 0 else "") + body.raw[lo:c0]
        context = (prefix + body.raw[c0:c1] + body.raw[c1:hi] + ("…" if hi < len(body.raw) else ""))
        context = context.replace("\n", " ")
        span = (len(prefix), len(prefix) + (c1 - c0))

        token_count = sum(1 for i in ordered if not (doc[i].is_punct or doc[i].is_space))
        return Occurrence(
            page=first.page + 1, line_no=first.line_no, section=first.section,
            matched_text=re.sub(r"\s+", " ", matched_text), phrase=fp.phrase,
            expected=fp.expected, fingerprint=fp.raw, match_type=mtype,
            token_count=token_count, context=context, context_span=span,
            pps_paper_count=fp.paper_count, example_doi=fp.example_doi,
            word_indices=word_idx,
        )
