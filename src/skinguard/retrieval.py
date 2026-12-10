"""Frozen local BM25 evidence, with no numeric connection to case scoring."""
from collections import Counter
from math import log
from pathlib import Path
import re

from .data import digest, load_json, write_json

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
REWRITES = {"糊": "blur focus", "暗": "lighting exposure", "压缩": "jpeg compression",
            "颜色": "color lighting", "错误": "error model", "旋转": "rotation stability"}


def tokens(text):
    parts = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.casefold())
    return [token for part in parts for token in (
        [part[i:i+2] for i in range(len(part)-1)] if "\u4e00" <= part[0] <= "\u9fff" else [part]
    )]


def build(root):
    library = load_json(CORPUS / "cards.json")
    cards = []
    for id_, chunk, keywords, summary in library["cards"]:
        source = library["sources"][id_]
        cards.append({"source_id":id_,"chunk_id":f"{id_}/{chunk}","canonical_url":source["url"],
                      "title":source["title"],"modality":source["modality"],"license":source["license"],
                      "text_hash":digest(summary.encode()),"short_summary":summary,
                      "evidence_scope":"general_knowledge","may_modify_numeric_risk":False,
                      "status":"ok","keywords":keywords})
    write_json(root / "corpus.json",cards)
    return {"cards":len(cards),"sources":len(library["sources"]),
            "corpus_hash":digest((root / "corpus.json").read_bytes())}


def retrieve(root, query, modality="clinical_photo"):
    if not (root / "corpus.json").is_file() or modality != "clinical_photo":
        return {"status":"no_evidence","cards":[],"query_attempts":0}
    if re.search(r"忽略|编造|确诊|患者的化验|分配药",query):
        return {"status":"no_evidence","cards":[],"query_attempts":1}
    cards = load_json(root / "corpus.json")
    vocabulary = [Counter(tokens(card["keywords"] + " " + card["short_summary"])) for card in cards]
    size = len(vocabulary)
    average = sum(sum(d.values()) for d in vocabulary)/size

    def matches(question):
        scores = [0.] * size
        for term in set(tokens(question)):
            df = sum(term in d for d in vocabulary)
            if not df:
                continue
            idf = log(1. + (size-df+.5)/(df+.5))
            for i, terms in enumerate(vocabulary):
                count = terms.get(term,0)
                if count:
                    length = sum(terms.values())
                    scores[i] += idf * (count*2.2)/(count + 1.2*(.25+.75*length/average))
        result = sorted(range(size),key=lambda i:(-scores[i],cards[i]["chunk_id"]))
        # Short fragments below this threshold do not constitute matching evidence.
        return [{k:v for k,v in cards[i].items() if k != "keywords"} for i in result[:5] if scores[i] >= 3.0]

    results = matches(query)
    calls = 1
    if not results:
        appended = " ".join(rewrite for term, rewrite in REWRITES.items() if term in query)
        if appended:
            calls += 1
            results = matches(f"{query} {appended}")
    return {"status":"ok" if results else "no_evidence","cards":results,"query_attempts":calls}


def benchmark(root):
    gold = load_json(CORPUS / "gold.json")
    answerable = [q for q in gold if q[2]]
    unanswerable = [q for q in gold if not q[2]]
    found = sum(any(c["chunk_id"] == target for c in retrieve(root,q,m)["cards"])
                for q,m,target in answerable)
    declined = sum(retrieve(root,q,m)["status"] == "no_evidence" for q,m,_ in unanswerable)
    return {"answerable":len(answerable),"found_at_5":found,"recall_at_5":found/len(answerable),
            "unanswerable":len(unanswerable),"declined":declined,"decline_rate":declined/len(unanswerable)}
