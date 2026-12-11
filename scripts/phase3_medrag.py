"""Build, query or audit the local StatPearls clinical-photo retrieval index."""

import argparse
import json
import re
import resource
import signal
import subprocess
import sys
import time
from html import unescape
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skinguard.data import write_json
from skinguard.phase3_medrag import (
    DEFAULT_ROOT, INTENTS, PROJECT, MedRAG, build_index, sha256_file,
)

AUDIT_DIR = PROJECT / "phase3/medrag"
QUESTIONS = AUDIT_DIR / "development_questions.json"


def benchmark(retriever):
    questions = json.loads(QUESTIONS.read_text())
    positive = []
    found_sources = {}
    for intent, anchors in questions["positive"]:
        packet = retriever.retrieve(intent)
        sources = [
            {key: evidence[key] for key in ("source_id", "source_url", "title", "section", "applicability", "citation_status")}
            for evidence in packet["evidence"]
        ]
        anchor_hit = any(term in source["title"].casefold() for source in sources for term in anchors)
        positive.append({"intent": intent, "query": packet["query"], "status": packet["status"],
                         "sources": sources, "anchor_in_top_5": anchor_hit,
                         "corpus_version": packet["corpus_version"], "query_id": packet["query_id"],
                         "raw_source_ids": packet.get("raw_source_ids", [])})
        for source in sources:
            found_sources[source["source_url"]] = source
    unsupported = [
        {"query": query, "status": retriever.retrieve(query)["status"]}
        for query in questions["unsupported"]
    ]
    modality = [
        {"intent": intent, "modality": modality, "status": retriever.retrieve(intent, modality=modality)["status"]}
        for intent, modality in questions["modality_mismatch"]
    ]
    source_count = sum(len(item["sources"]) for item in positive)
    verified = sum(source["citation_status"] == "verified" for item in positive for source in item["sources"])
    report = {
        "mode": "real offline retrieval against StatPearls subset",
        "question_spec_sha256": sha256_file(QUESTIONS), "scope": questions["purpose"],
        "human_independent_reviews": 0,
        "positive": positive, "unsupported": unsupported, "modality_mismatch": modality,
        "aggregate": {
            "positive_count": len(positive),
            "positive_returned_evidence": sum(item["status"] == "ok" for item in positive),
            "positive_title_anchor_hits_at_5": sum(item["anchor_in_top_5"] for item in positive),
            "toc_locatable_evidence": verified,
            "returned_evidence": source_count,
            "unique_source_pages": len(found_sources),
            "unsupported_declined": sum(item["status"] == "no_relevant_evidence" for item in unsupported),
            "modality_mismatch_declined": sum(item["status"] == "no_relevant_evidence" for item in modality),
        },
    }
    return report


def public_page(url, proxy):
    result = subprocess.run(
        ["curl", "--silent", "--show-error", "--max-time", "20", "--proto", "=https",
         "--proxy", proxy, "--write-out", "\n%{http_code}\n%{redirect_url}", url],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=22,
        check=True,
    )
    text, status, destination = result.stdout.rsplit("\n", maxsplit=2)
    return text, int(status), destination


def check_links(report, proxy, count):
    """Check public references only. No local case observations enter the request."""
    sample = {}
    for query in report["positive"]:
        for source in query["sources"]:
            if source["source_url"] not in sample:
                sample[source["source_url"]] = source
                break
        if len(sample) >= count:
            break
    checks = []
    for url, source in sample.items():
        if not re.fullmatch(
            r"https://www\.ncbi\.nlm\.nih\.gov/sites/books/n/statpearls/(?:[a-z]+-)*article-\d+/\?report=reader",
            url,
        ):
            raise ValueError("invalid public Bookshelf citation")
        item = dict(source, locatable=False)
        try:
            page, status, destination = public_page(url, proxy)
            if status in {301, 302, 303, 307, 308} and re.fullmatch(
                r"https://www\.ncbi\.nlm\.nih\.gov/sites/books/NBK\d+/\?report=reader", destination,
            ):
                item["verified_redirect"] = destination
                time.sleep(0.4)
                page, status, _ = public_page(destination, proxy)
            item["http_status"] = status
            chapter = re.search(r'<meta name="citation_title" content="([^"]+)">', page)
            nbk = re.search(r'<meta name="ncbi_pcid" content="/(NBK\d+)/', page)
            if chapter and nbk:
                online_title = unescape(chapter[1])
                item["online_title"] = online_title
                item["bookshelf_id"] = nbk[1]
                item["locatable"] = status == 200 and online_title.casefold() == source["title"].casefold()
                item["section_anchor_found"] = source["source_id"].split("/")[1] in page
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            item["transport_error"] = type(error).__name__
        checks.append(item)
        time.sleep(0.4)
    return {"public_chapter_requests": len(checks),
            "exact_title_matches": sum(item["locatable"] for item in checks), "checks": checks}


def _cancel_build(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--output", type=Path)
    build.add_argument("--archive", type=Path)
    build.add_argument("--toc", type=Path)
    build.add_argument("--expected-archive-sha256")
    build.add_argument("--expected-toc-sha256")
    query = sub.add_parser("query")
    query.add_argument("intent", choices=sorted(INTENTS))
    query.add_argument("--modality", default="clinical_photo")
    audit = sub.add_parser("benchmark")
    audit.add_argument("--output", type=Path)
    audit.add_argument("--verify-public-links", type=int, default=0, choices=range(21))
    audit.add_argument("--public-proxy")
    args = parser.parse_args()
    retriever = MedRAG(args.root)
    if args.command == "build":
        signal.signal(signal.SIGTERM, _cancel_build)
        archive = args.archive or args.root / "statpearls.tar.gz"
        toc = args.toc or args.root / "chapters.html"
        if args.expected_archive_sha256 and sha256_file(archive) != args.expected_archive_sha256:
            parser.error("archive checksum does not match expected snapshot")
        if args.expected_toc_sha256 and sha256_file(toc) != args.expected_toc_sha256:
            parser.error("TOC checksum does not match expected snapshot")
        result = build_index(args.root, archive, toc)
        result["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["index_sha256_this_build"] = sha256_file(args.root / "index.sqlite")
        write_json(args.output or args.root / "manifest.json", result)
    elif args.command == "query":
        result = retriever.retrieve(args.intent, modality=args.modality)
    else:
        if retriever.manifest() is None:
            parser.error("a complete StatPearls index is required")
        result = benchmark(retriever)
        if args.verify_public_links:
            if not args.public_proxy:
                parser.error("--public-proxy is required for the explicit external citation check")
            result["public_link_verification"] = check_links(result, args.public_proxy, args.verify_public_links)
        write_json(args.output or args.root / "development_benchmark.json", result)
        result = result["aggregate"] | {
            "public_exact_title_matches": result.get("public_link_verification", {}).get("exact_title_matches")
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
