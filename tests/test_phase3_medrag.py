from io import BytesIO
from tarfile import TarInfo, open as tar_open

from skinguard.phase3_medrag import MedRAG, build_index


CHAPTER = b"""<book-part-wrapper xmlns:xlink="http://www.w3.org/1999/xlink">
<book-meta><permissions><license xlink:href="https://creativecommons.org/licenses/by-nc-nd/4.0/"/></permissions></book-meta>
<book-part><book-part-meta><title-group><title>Visible Skin Lesion</title></title-group></book-part-meta>
<body><sec id="article-1.s1"><title>History and Physical</title>
<p>A clinical examination may show a lesion with an irregular border and asymmetric shape. The feature can be recorded on visible skin and compared with other surface findings.</p>
<p>Dermoscopy reveals dotted vessels and an irregular border at high magnification.</p>
</sec></body></book-part></book-part-wrapper>"""


def test_statpearls_index_citations_and_applicability(tmp_path):
    toc = tmp_path / "toc.html"
    toc.write_text('<a class="toc-item" href="/sites/books/n/statpearls/article-1/?report=reader">Visible Skin Lesion</a>')
    archive = tmp_path / "sample.tar.gz"
    with tar_open(archive, "w:gz") as target:
        item = TarInfo("statpearls_NBK430685/article-1.nxml")
        item.size = len(CHAPTER)
        target.addfile(item, BytesIO(CHAPTER))

    manifest = build_index(tmp_path, archive, toc)
    retriever = MedRAG(tmp_path)
    result = retriever.retrieve("irregular_border")
    assert manifest["documents"] == 1
    assert manifest["excluded_dedicated_modality_chunks"] == 1
    assert result["status"] == "ok"
    assert result == retriever.retrieve("irregular_border")
    evidence, = result["evidence"]
    assert evidence["source_url"] == "https://www.ncbi.nlm.nih.gov/sites/books/n/statpearls/article-1/?report=reader"
    assert evidence["citation_status"] == "verified"
    assert evidence["applicability"] == "clinical_photo"
    assert evidence["may_modify_numeric_risk"] is False
    assert "Dermoscopy" not in evidence["excerpt"]


def test_medrag_fail_closed_on_unapproved_queries_or_wrong_modality(tmp_path):
    retriever = MedRAG(tmp_path)
    assert retriever.retrieve("arbitrary unregistered text")["status"] == "no_relevant_evidence"
    assert retriever.retrieve("asymmetry", modality="dermoscopy")["status"] == "no_relevant_evidence"
    assert retriever.retrieve("asymmetry")["status"] == "source_unavailable"


def test_medrag_authorization_denial_precedes_opening_index(tmp_path):
    packet = MedRAG(tmp_path).retrieve("irregular_border", authorized=False)
    assert packet["status"] == "authorization_blocked"
    assert packet["evidence"] == []
    assert packet["query_attempts"] == 0
