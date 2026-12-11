"""Offline MedRAG StatPearls adaptation for general clinical-photo evidence."""

import hashlib
import json
import os
import re
import sqlite3
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path

from .retrieval import tokens

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / ".runtime/phase3/medrag"
ARCHIVE_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
TOC_URL = "https://www.ncbi.nlm.nih.gov/sites/books/NBK430685/toc/?report=reader"
UPSTREAM = "https://github.com/gzxiong/MedRAG"
UPSTREAM_COMMIT = "7599a728a28789fd601728c08d313b1148051f41"
CORPUS = "MedRAG_derm_subset"
INDEX_VERSION = "statpearls-fts5-v2"
LICENSE = "https://creativecommons.org/licenses/by-nc-nd/4.0/"
BOOKSHELF = "https://www.ncbi.nlm.nih.gov"
XLINK = "{http://www.w3.org/1999/xlink}href"
TOC_LINK = re.compile(r"/sites/books/n/statpearls/((?:[a-z]+-)*article-\d+)/\?report=reader")
SECTIONS = {
    "history and physical", "history and physical examination", "clinical presentation",
    "evaluation", "clinical significance", "differential diagnosis", "introduction",
}
DERMATOLOGY_TITLE = re.compile(
    r"\b(?:skin|cutaneous|teledermatolog\w*|dermatolog\w*|dermatosis|dermatoses|dermatitis|eczema|"
    r"psoriasis|keratos\w*|keratoderma|melanoma|nevus|nevi|lentig\w*|basal cell carcinoma|"
    r"intraepidermal carcinoma|seborrheic|impetigo|vitiligo|pigment\w*|hyperpigment\w*|"
    r"hypopigment\w*|telangiecta\w*|hemangioma|angioma|tinea|rosacea|acne|urticaria|"
    r"pityriasis|erythema|bullous|lichen|papul\w*|epidermal|porokeratosis|alopecia|"
    r"onych\w*|verruca\w*|venous ulcers?|pyoderma|solar lentigines|freckles)\b", re.I
)
CHAPTER_MODALITY = re.compile(
    r"\b(?:dermoscop\w*|histopatholog\w*|pathology|biopsy|oral|ocular|retin\w*|"
    r"mucosal|myringitis|nasopharyngeal|esophageal)\b", re.I
)
DEDICATED_MODALITY = re.compile(
    r"\b(?:dermoscop\w*|dermatoscop\w*|histopatholog\w*|on histology|microscop\w*|"
    r"immunohistochem\w*|magnification|skin biopsy|polarized light|reflectance confocal)\b", re.I
)
VISIBLE_LANGUAGE = re.compile(
    r"\b(?:clinical (?:examination|inspection|appearance|features)|physical examination|"
    r"visually|visible|naked eye|clinical photographs?)\b", re.I
)

INTENTS = {
    "irregular_border": ("What are limits of irregular lesion borders on clinical photographs?",
                         ("irregular border", "irregular borders", "ill defined borders", "well demarcated", "border irregularity")),
    "asymmetry": ("What does clinical lesion shape asymmetry describe?",
                  ("asymmetry", "asymmetric", "symmetrical", "symmetry")),
    "color_variation": ("What are limitations of visible lesion color variation?",
                        ("color variation", "color variegation", "variegated colors", "variegated pigmentation", "different colors", "color changes")),
    "scale": ("How is visible scale described on a clinical skin photograph?",
              ("scaly", "scaling", "fine scale", "surface scale", "silvery scale", "hyperkeratotic")),
    "crust": ("How is visible crust described in clinical skin inspection?",
              ("crust", "crusts", "crusted", "crusting")),
    "ulceration": ("How is surface ulceration described in visible skin lesions?",
                   ("ulceration", "ulcerated", "erosion", "erosions")),
    "erythema": ("How is visible redness described on clinical skin inspection?",
                 ("erythema", "erythematous", "reddish")),
    "pigmentation": ("What patterns of visible skin pigmentation can be described?",
                     ("pigmentation", "hypopigmentation", "hyperpigmentation", "pigmented lesion")),
    "texture": ("How do clinical descriptions characterize surface texture?",
                ("rough surface", "velvety", "waxy", "texture", "verrucous")),
    "low_image_quality": ("What limitations do lighting, focus and exposure introduce to ordinary dermatology photographs?",
                          ("clinical photography", "clinical photographs", "poor lighting", "out of focus", "image quality", "quality of images", "high quality images", "image resolution", "quality of clinical image", "quality of clinical data", "quality of image capture")),
    "general_visible_morphology": ("How is observable skin lesion morphology described at clinical examination?",
                                  ("skin lesions", "lesion morphology", "clinical appearance", "clinical features")),
    "papule": ("How are papules and their visible morphology described?", ("papule", "papules")),
    "plaque": ("How are plaques and their visible morphology described?", ("plaque", "plaques")),
    "nodule": ("How are nodules and their visible morphology described?", ("nodule", "nodules")),
    "macule": ("How are macules and their visible morphology described?", ("macule", "macules")),
    "vesicle": ("How are vesicles and their visible morphology described?", ("vesicle", "vesicles")),
    "pustule": ("How are pustules and their visible morphology described?", ("pustule", "pustules")),
    "darker_skin": ("What limitations apply to visible redness in darker skin pigmentation?", ("darker skin", "skin of color", "dark skin")),
    "vascular_surface": ("What are limitations of visible superficial vessels in skin lesions?", ("telangiectasia", "telangiectasias", "telangiectatic")),
    "peripheral_surface": ("How is surface scale at a visible lesion edge described?", ("leading edge", "peripheral scale", "scaly border", "raised border")),
}


class ChapterLinks(HTMLParser):
    """Accept only the archive-to-online chapter identifiers present in the source TOC."""

    def __init__(self):
        super().__init__()
        self.links = {}

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        attrs = dict(attrs)
        href = attrs.get("href", "")
        match = TOC_LINK.fullmatch(href)
        if match and "toc-item" in attrs.get("class", "").split():
            self.links[match[1]] = BOOKSHELF + href


def sha256_file(path):
    with open(path, "rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
        return hasher.hexdigest()


def _text(element):
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _sections(body, title):
    for section in body.findall(".//sec"):
        heading = _text(section.find("title"))
        clinical_section = heading.casefold() in SECTIONS
        photo_workflow = title.casefold() == "teledermatology" and heading.casefold() in {
            "definition/introduction", "issues of concern",
        }
        if clinical_section or photo_workflow:
            yield heading, section.get("id", ""), [
                _text(element) for element in section if element.tag in {"p", "list"}
            ]


def _rows(chapter_id, url, document, counts):
    meta = document.find("./book-part/book-part-meta")
    body = document.find("./book-part/body")
    license_el = document.find("./book-meta/permissions/license")
    if license_el is None or license_el.get(XLINK, "").replace("http:", "https:") != LICENSE:
        counts["excluded_license_chapters"] += 1
        return
    if meta is None or body is None:
        return
    title = _text(meta.find("./title-group/title"))
    if not title or "(archived)" in title.casefold():
        return
    if not DERMATOLOGY_TITLE.search(title) or CHAPTER_MODALITY.search(title):
        counts["excluded_out_of_scope_chapters"] += 1
        return
    names = meta.findall('./contrib-group/contrib[@contrib-type="author"]/name')
    authors = "; ".join(
        " ".join(filter(None, (_text(name.find("given-names")), _text(name.find("surname")))))
        for name in names
    )
    for heading, section_id, texts in _sections(body, title):
        for offset, content in enumerate(texts):
            if len(content) < 65:
                continue
            has_modality = DEDICATED_MODALITY.search(content)
            if has_modality and not VISIBLE_LANGUAGE.search(content):
                counts["excluded_dedicated_modality_chunks"] += 1
                continue
            applicability = "general" if has_modality or not VISIBLE_LANGUAGE.search(content) else "clinical_photo"
            chunk_id = f"{chapter_id}/{section_id or heading}/{offset}"
            yield chunk_id, chapter_id, title, heading, content, url, authors, applicability


def build_index(root, archive, toc):
    """Stream vetted NCBI members into a temporary index and atomically publish it."""
    root, archive, toc = Path(root), Path(archive), Path(toc)
    started = time.monotonic()
    root.mkdir(parents=True, exist_ok=True)
    toc_parser = ChapterLinks()
    toc_parser.feed(toc.read_text(encoding="utf-8"))
    if not toc_parser.links:
        raise ValueError("NCBI TOC does not contain StatPearls chapter links")
    sha = sha256_file(archive)
    counts = dict(
        documents=0, chunks=0, chapter_files=0, excluded_license_chapters=0,
        excluded_unresolved_chapters=0, excluded_dedicated_modality_chunks=0,
        excluded_out_of_scope_chapters=0,
        malformed_chapters=0,
    )
    with tempfile.TemporaryDirectory(prefix="building-", dir=root) as staging:
        path = Path(staging) / "index.sqlite"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.executescript("""
                CREATE TABLE metadata (manifest TEXT NOT NULL);
                CREATE VIRTUAL TABLE passages USING fts5(
                    chunk_id UNINDEXED, chapter_id UNINDEXED, title, heading, content,
                    url UNINDEXED, authors UNINDEXED, applicability UNINDEXED,
                    tokenize='porter unicode61'
                );
            """)
            with tarfile.open(archive, mode="r|gz") as source:
                for member in source:
                    if not member.isfile() or not member.name.endswith(".nxml"):
                        continue
                    counts["chapter_files"] += 1
                    chapter_id = Path(member.name).stem
                    if chapter_id not in toc_parser.links:
                        counts["excluded_unresolved_chapters"] += 1
                        continue
                    if member.size > 16 * 1024 * 1024:
                        raise ValueError("oversized StatPearls XML")
                    try:
                        with source.extractfile(member) as xml:
                            document = ET.parse(xml).getroot()
                    except ET.ParseError:
                        counts["malformed_chapters"] += 1
                        continue
                    rows = list(_rows(chapter_id, toc_parser.links[chapter_id], document, counts))
                    if rows:
                        db.executemany("INSERT INTO passages VALUES (?,?,?,?,?,?,?,?)", rows)
                        counts["chunks"] += len(rows)
                        counts["documents"] += 1
            if not counts["chunks"]:
                raise ValueError("no authorized StatPearls clinical passages could be indexed")
            db.execute("INSERT INTO passages(passages) VALUES ('optimize')")
            manifest = {
                "corpus": CORPUS, "archive_url": ARCHIVE_URL, "archive_bytes": archive.stat().st_size,
                "archive_sha256": sha, "toc_url": TOC_URL, "toc_sha256": sha256_file(toc),
                "toc_links": len(toc_parser.links), "license": LICENSE, "publisher": "StatPearls Publishing LLC",
                "distribution": "local non-commercial retrieval; no corpus or excerpts in review bundle",
                "upstream": UPSTREAM, "upstream_commit": UPSTREAM_COMMIT,
                "retriever": "SQLite FTS5 BM25", "index_version": INDEX_VERSION,
                "index_sections": sorted(SECTIONS), "sqlite_version": sqlite3.sqlite_version,
                "teledermatology_additional_sections": ["Definition/Introduction", "Issues of Concern"],
                "admission": "NCBI TOC match, CC BY-NC-ND 4.0, dermatology title, clinical sections",
                "excluded_title_pattern": CHAPTER_MODALITY.pattern,
                "inclusion_title_pattern": DERMATOLOGY_TITLE.pattern,
                "build_seconds": round(time.monotonic() - started, 3),
                **counts,
            }
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(manifest),))
        os.replace(path, root / "index.sqlite")
    return dict(manifest, index_bytes=(root / "index.sqlite").stat().st_size)


def _excerpt(content, phrases):
    sentences = re.split(r"(?<=[.!?])\s+", content)
    for index, sentence in enumerate(sentences):
        normalized = f" {' '.join(tokens(sentence))} "
        if any(f" {phrase} " in normalized for phrase in phrases):
            window = " ".join(sentences[index: index + 3])
            return " ".join(window.split()[:120])
    return " ".join(content.split()[:120])


class MedRAG:
    def __init__(self, root=DEFAULT_ROOT):
        self.path = Path(root) / "index.sqlite"

    def _connect(self):
        return sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)

    @staticmethod
    def _manifest(db):
        manifest, = db.execute("SELECT manifest FROM metadata").fetchone()
        manifest = json.loads(manifest)
        if manifest["index_version"] != INDEX_VERSION or manifest["corpus"] != CORPUS:
            raise ValueError("unsupported StatPearls index")
        return manifest

    def manifest(self):
        try:
            with closing(self._connect()) as db:
                return dict(self._manifest(db), index_bytes=self.path.stat().st_size)
        except (sqlite3.Error, OSError, KeyError, TypeError, ValueError):
            return None

    def retrieve(self, intent, modality="clinical_photo", k=8, *, authorized=True):
        query, phrases = INTENTS.get(intent, ("", ())) if isinstance(intent, str) else ("", ())
        body = {
            "query_id": None, "query": query, "corpus_version": None,
            "retriever": "SQLite FTS5 BM25", "index_version": INDEX_VERSION,
            "evidence": [], "scope": "general_knowledge", "query_attempts": 0,
        }
        if not authorized:
            return dict(body, status="authorization_blocked")
        if not phrases or modality != "clinical_photo":
            return dict(body, status="no_relevant_evidence")
        if type(k) is not int or not 1 <= k <= 8:
            raise ValueError("retrieval k must be between 1 and 8")
        # Only registered literals enter the MATCH expression. No case data or arbitrary URL is read.
        match = " OR ".join(f'content:"{phrase}"' for phrase in phrases)
        try:
            with closing(self._connect()) as db:
                manifest = self._manifest(db)
                version = manifest["archive_sha256"]
                key = json.dumps([version, manifest["toc_sha256"], INDEX_VERSION, query, phrases, modality, k])
                body.update(corpus_version=version, query_id=hashlib.sha256(key.encode()).hexdigest()[:24], query_attempts=1)
                records = db.execute("""
                    SELECT *, bm25(passages) AS rank FROM passages
                    WHERE passages MATCH ? ORDER BY rank, chunk_id LIMIT 80
                """, (match,)).fetchall()
        except sqlite3.OperationalError as error:
            status = "timeout" if getattr(error, "sqlite_errorcode", None) in {
                sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED
            } else "source_unavailable"
            return dict(body, status=status)
        except (sqlite3.Error, OSError, KeyError, TypeError, ValueError):
            return dict(body, status="source_unavailable")
        raw = []
        used_chapters = set()
        for chunk_id, chapter_id, title, heading, content, url, authors, applicability, rank in records:
            if chapter_id in used_chapters:
                continue
            used_chapters.add(chapter_id)
            evidence_id = "ev_" + hashlib.sha256(f"{version}:{chunk_id}".encode()).hexdigest()[:20]
            raw.append({"evidence_id": evidence_id, "source_id": chunk_id, "title": title,
                        "section": heading, "source_url": url, "authors": authors,
                        "publication": "StatPearls, NCBI Bookshelf", "license_url": LICENSE,
                        "pmid_or_doi": None, "retrieval_score": -rank, "source_type": "clinical_reference",
                        "excerpt": _excerpt(content, phrases), "applicability": applicability,
                        "limitations": "General educational reference; cannot establish any finding in a specific image.",
                        "citation_status": "verified", "may_modify_numeric_risk": False})
            if len(raw) >= k:
                break
        body["raw_source_ids"] = [item["source_id"] for item in raw]
        body["evidence"] = raw[:5]
        return dict(body, status="ok" if raw else "no_relevant_evidence")
