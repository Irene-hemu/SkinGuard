"""Numeric feedback with local, source-bound technical relevance hints."""
from contextlib import closing
import re

from .phase3_medrag import MedRAG, INTENTS, DEDICATED_MODALITY
from .phase3_monet import MONET
from .phase4_value import order
from .phase4_window import TOOLS
from .runtime import SECOND

PANELS = {
    "contour": {"irregular_border":"irregular_border", "asymmetry":"asymmetry"},
    "surface": {"scale":"scale", "crust":"crust", "ulceration":"ulcer"},
}
EXCLUDE = re.compile(r"\b(biops\w*|histolog\w*|palpat\w*|mucosa\w*|treatment|therapy)\b", re.I)


def retrieve(panel):
    """Filter the corpus before ranking and keep only matching observation sentences."""
    index = MedRAG()
    version = index.manifest()["archive_sha256"]
    records = []
    with closing(index._connect()) as db:
        for intent, feature in PANELS[panel].items():
            phrases = INTENTS[intent][1]
            query = " OR ".join(f'content:"{term}"' for term in phrases)
            matches = db.execute("""
                SELECT chunk_id,chapter_id,content,url FROM passages
                WHERE passages MATCH ? AND applicability='clinical_photo'
                ORDER BY bm25(passages),chunk_id LIMIT 40
            """,(query,))
            chapters = set()
            for source, chapter, content, url in matches:
                if chapter in chapters or not url.startswith("https://www.ncbi.nlm.nih.gov/"):
                    continue
                for sentence in re.split(r"(?<=[.!?])\s+",content):
                    if EXCLUDE.search(sentence) or DEDICATED_MODALITY.search(sentence):
                        continue
                    if any(re.search(r"\b"+re.escape(word)+r"\b",sentence,re.I) for word in phrases):
                        records.append({"source":source,"url":url,"version":version,"feature":feature})
                        chapters.add(chapter)
                        break
                if len(chapters) >= 3:
                    break
    return records


def window(cases, scores, session, k, remaining, knowledge, cache):
    ranked = order(scores)
    threshold = scores[ranked[k-1]]
    priority = sorted(ranked,key=lambda c: abs(scores[c]-threshold))
    eligible = [c for c in priority if len(session.visible(c)[1]) < len(TOOLS)]
    follow = [c for c in eligible if session.visible(c)[1]][:2]
    chosen = follow + [c for c in eligible if c not in follow][:6-len(follow)]
    slots, options, evidence = [], {}, {}
    for c in sorted(chosen,key=priority.index):
        seen = session.visible(c)[1]
        slot = len(slots)+1
        available = [t for t in TOOLS if t not in seen]
        row = {"slot":slot,"base":round(float(cases[c]["p"]),2),"risk":round(float(scores[c]),2),
               "tools":[TOOLS[t] for t in available]}
        if seen.get(SECOND) is not None:
            dino = float(seen[SECOND][0])
            row["dino"] = round(dino,2)
            gap = abs(dino-cases[c]["p"])
            if knowledge and gap >= .10 and MONET in available:
                records = []
                for panel in PANELS:
                    if panel not in cache:
                        cache[panel] = retrieve(panel)
                    records.extend(cache[panel])
                if records:
                    evidence[str(slot)+"M"] = records
                    row["match"] = ["M"]
        for t in available:
            options[str(slot)+TOOLS[t]] = (c,t)
        slots.append(row)
    return {"slots":slots,"count":min(5,remaining,len(slots)),"remaining":remaining,
            "cutoff":round(float(threshold),2)}, options, evidence


def rule(view):
    rows = sorted(view["slots"],key=lambda r:not r.get("match"))
    actions = [str(r["slot"])+r.get("match",r["tools"])[0] for r in rows[:view["count"]]]
    return {"actions":actions,"stop":False,"reason":"boundary"}
