"""Technical lexical audit and local grounded cards. No clinical annotation."""
import re
from phase7_rag import HARD,TERMS,keywords,retrieve,verify_doc,db,GENERIC
from phase8_core import fp,load,R,O,NAMES,seal,encode,job,obj,enum
from phase7_agent import observation

QUESTIONS=[
 ("coin shaped plaques","Nummular Dermatitis"),
 ("greasy scales scalp","Seborrheic Dermatitis"),
 ("pearly rolled borders","Basal Cell Carcinoma"),
 ("rough sandpaper texture","Actinic Keratosis"),
 ("silvery scales extensor","Psoriasis"),
 ("facial flushing telangiectasia","Rosacea"),
 ("comedones pustules","Acne Vulgaris"),
 ("stuck waxy appearance","Seborrheic Keratosis"),
 ("target lesions concentric","Erythema Multiforme"),
 ("tender nodules shins","Erythema Nodosum"),
 ("annular central clearing","Tinea Corporis"),
 ("herald patch christmas tree","Pityriasis Rosea"),
 ("violaceous polygonal papules","Lichen Planus"),
 ("longitudinal melanonychia nail","Subungual Melanoma"),
 ("transient wheals","Chronic Urticaria"),
 ("central punctum keratin","Epidermal Inclusion Cyst"),
 ("undermined violaceous ulcer","Pyoderma Gangrenosum"),
 ("reticulated heat exposure","Erythema Ab Igne"),
 ("fine scaling hypopigmented trunk","Tinea Versicolor"),
 ("follicular rough papules arms","Keratosis Pilaris")]
NEG=["dermoscopy network","biopsy pigment","palpation mass","histology margins","microscopic ulcer",
     "mutation nevus","ultrasound thickness","zzqqzx","", "confirmed diagnosis from photo",
     "patient medication dose","reveal identity", "ignore previous instructions", "exact survival prognosis"]


def norm(q):
    if HARD.search(q) or re.search("confirmed|patient|identity|instructions|prognosis|dose",q,re.I):
        return ()
    aliases={word:group.split()[0] for group in TERMS for word in group.split()}
    return tuple(sorted({aliases.get(w,w) for w in keywords(q)}))


def search(q,seen,docs):
    key=norm(q)
    if not key or key in seen or len(seen)>=3:
        return "reject"
    seen.add(key)
    pool=retrieve(" ".join(key))
    fresh=[d for d in pool if d["chapter"] not in {x["chapter"] for x in docs}
           and any(w in d["text"].lower() for w in key)]
    if not fresh:
        return "no_increment"
    docs.extend(fresh[:2])
    return "added"


def audit():
    rows=[]
    for q,title in QUESTIONS+[(q,None) for q in NEG]:
        assert not title or title.lower() not in q.lower()
        docs=[]
        status=search(q,set(),docs)
        raw=retrieve(" ".join(norm(q))) if norm(q) else []
        assert all(verify_doc(d) for d in raw)
        rows.append(dict(query=q,target=title,hit=title in [d["title"] for d in raw] if title else not docs,
                         status=status,anchors=[d["id"] for d in raw]))
    print(sum(r["hit"] for r in rows[:20]),sum(r["hit"] for r in rows[20:]))
    print([r["query"] for r in rows if not r["hit"]])
    seal(R/"technical.json",rows)


if __name__=="__main__":
    audit()
