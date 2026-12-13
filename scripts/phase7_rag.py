"""Local StatPearls FTS. Returned text is untrusted general context only."""
import re
import sqlite3
from functools import lru_cache
from phase7_common import INDEX, NAMES, OUT, fp, load, seal

HARD = re.compile(r"dermoscop|dermatoscop|histolog|histopath|biops|palpat|microscop|immunostain|ultrasound|genomic|histochem|immunohisto|patholog|confocal|mutation|cytolog", re.I)
TERMS = ["scale scaling scaly", "crust crusted crusting", "erosion erosions", "ulcer ulceration ulcerated",
         "erythema erythematous", "pigment pigmentation pigmented", "plaque plaques", "papule papules",
         "fissure fissures", "asymmetry asymmetric", "irregular borders", "variegated color"]
STOP = set("what are can with that from does this skin appearance clinical lesion lesions photo visible may which mimic features review uncertainty uncertainty risk model models explain suggest suggestive concerning support signs photograph differential limitations versus missing without when should general findings about could cancer".split())
GENERIC = "skin cancer melanoma clinical presentation"
STATIC = ("Basal Cell Carcinoma", "Cutaneous Squamous Cell Carcinoma", "Malignant Melanoma",
          "Seborrheic Keratosis", "Psoriasis", "Actinic Keratosis")


@lru_cache(None)
def db():
    con = sqlite3.connect(f"file:{INDEX}?mode=ro&immutable=1", uri=True)
    con.row_factory = sqlite3.Row
    return con


def keywords(query):
    if HARD.search(query) or re.search(r"[^a-zA-Z0-9 .,?()'/:_-]", query):
        return []
    return list(dict.fromkeys(w for w in re.findall("[a-z]{4,}", query.lower()) if w not in STOP))[:16]


@lru_cache(8192)
def retrieve(query):
    words = keywords(query)
    if not words:
        return []
    expr = " OR ".join('"' + w + '"' for w in words)
    sql = """select *,bm25(passages,0,0,3,0,1) as score from passages
          where passages match ? and heading in ('History and Physical','Introduction','Differential Diagnosis')
          order by score,chunk_id limit 60"""
    result = []
    for r in db().execute(sql, (expr,)):
        if any(a["chapter"] == r["chapter_id"] for a in result):
            continue
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', r["content"])
                     if len(s.strip()) >= 30 and not HARD.search(s)]
        if not sentences:
            continue
        def relevance(s):
            return sum(w in s.lower() for w in words)
        s = max(sentences, key=relevance)
        if not relevance(s) and not relevance(r["title"]):
            continue
        result.append(dict(id=r["chunk_id"], chapter=r["chapter_id"], title=r["title"],
                           section=r["heading"], url=r["url"], text=s[:235],
                           applicability=r["applicability"], limitation="general context only; conflict unknown"))
        if len(result) == 5:
            break
    return result


def panel(queries):
    if len(queries) > 3:
        raise ValueError("query budget")
    results = [retrieve(q) for q in queries]
    docs = {}
    for i in range(5):
        for group in results:
            if i < len(group):
                docs.setdefault(group[i]["chapter"], group[i])
    return list(docs.values())[:5]


def fixed(case):
    pct = case["pct"]
    if pct is None:
        return ["clinical photograph skin cancer visual uncertainty melanoma mimics"]
    top = sorted(range(12), key=lambda j: -pct[j])[:3]
    intent = "differential benign mimics" if abs(case["F"][0]-case["D"][0]) >= .1 else "skin cancer warning morphology"
    return [f"clinical photo {TERMS[top[0]]} {TERMS[i]} {intent}?" for i in top[1:]]


def visible(docs):
    return [dict(index=i+1, title=d["title"], context=d["applicability"], quote=d["text"])
            for i,d in enumerate(docs)]


def verify_doc(doc):
    row = db().execute("select * from passages where chunk_id=?", (doc["id"],)).fetchone()
    return bool(row and doc["text"] in row["content"] and not HARD.search(doc["text"])
                and all(row[k] == doc[v] for k,v in zip(["chapter_id","title","heading","url","applicability"],
                                                        ["chapter","title","section","url","applicability"])))


# Source-directed synthetic navigation questions, distinct chapters and intentions.
TOPICS = [
    ("Impetigo","honey crusted eruption"), ("Vitiligo","depigmented patches"),
    ("Onychomycosis","nail discoloration"), ("Pityriasis Alba","hypopigmented face patches"),
    ("Cutaneous Horn","keratin projection"), ("Eczema","flexural rash"),
    ("Traction Alopecia","hairline thinning"), ("Tinea Pedis","interdigital scaling"),
    ("Cutaneous Larva Migrans","serpiginous tracks"), ("Lichen Nitidus","tiny shiny papules"),
    ("Nevus Sebaceus","yellow scalp plaque"), ("Tinea Capitis","broken hairs"),
    ("Tinea Cruris","groin rash"), ("Spider Angioma","radiating vessels"),
    ("Blue Nevus","blue solitary lesion"), ("Bullous Pemphigoid","tense blisters"),
    ("Diaper Dermatitis","diaper distribution"), ("Acne Conglobata","grouped comedones"),
    ("Erythema Infectiosum","cheek rash"), ("Alopecia Areata","patchy hair loss")]
NEG = ["dermoscopy network", "palpation depth", "histology margins", "biopsy staining",
       "microscopy mites", "zxqvxx", "ultrasound thickness", "genomic subtype",
       "confocal nests", "qzzvmm"]


def audit():
    questions = []
    for i,(title,topic) in enumerate(TOPICS):
        anchors = [r[0] for r in db().execute("select chunk_id from passages where title=? order by 1",(title,))]
        assert anchors, title
        questions.append(dict(split="dev" if i<13 else "held", query=f"Which clinical appearance in {title} may explain {topic}?", anchors=anchors))
    questions.extend(dict(split="dev" if i<7 else "held",query=q,anchors=[]) for i,q in enumerate(NEG))
    seal(OUT/"P1_QUESTIONS.json", questions)
    old = load("phase3/medrag/development_benchmark.json")["positive"]
    held = load("phase4/medical_review/held_questions.json")["questions"]
    existing = {r["query"] for r in old} | {r[1] for r in held}
    previous = {s["source_id"] for r in old for s in r["sources"]}
    results = []
    for row in questions:
        q = row["query"]
        assert q not in existing
        docs = retrieve(q)
        ids = [d["id"] for d in docs]
        assert all(verify_doc(d) for d in docs)
        results.append(dict(split=row["split"], query=q, ids=ids, old=len(previous.intersection(ids)),
                            positive=bool(row["anchors"]), hard=bool(HARD.search(q)),
                            passed=bool(set(ids).intersection(row["anchors"])) if row["anchors"] else not ids))
    seal(OUT/"P1_QUESTION_RESULTS.json",results)
    for split in ["dev","held"]:
        for positive in [True,False]:
            group = [r for r in results if r["split"]==split and r["positive"]==positive]
            print(split,positive,sum(r["passed"] for r in group),len(group))
            assert sum(r["passed"] for r in group)>=.8*len(group)
    assert all(r["passed"] for r in results if r["hard"])
    print("distinct positive panels",len({fp(r["ids"]) for r in results if r["positive"]}))


if __name__=="__main__":
    audit()
