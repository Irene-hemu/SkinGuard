"""Trusted splitter. Export only each fitting role, never expose outcomes to inference."""
from phase7_common import P0, RUN, load, seal, fp, OUT


def split(folds, cohort):
    roles = {}
    for f, data in folds.items():
        fit, hold = data["risk_oof"], data["outer_hold"]
        assert fit.keys() == cohort.keys()-hold.keys()
        assert not {cohort[c]["cluster"] for c in fit}.intersection(cohort[c]["cluster"] for c in hold)
        roles[f] = {c:cohort[c]["y"] for c in fit}
    return roles


def cohort():
    return {r["id"]:r for p in (P0/"data/truth").glob("*.json") for r in load(p)}


if __name__=="__main__":
    rows = cohort()
    assert len(rows)==1512
    folds = load(".runtime/phase4/nested_predictions.json")["folds"]
    roles = split(folds, rows)
    inner = load(P0/"inner.json")
    proofs = {}
    for f,y in roles.items():
        subset = {c:rows[c] for c in y}
        split({k:d for k,d in inner.items() if k.startswith(f+"-")}, subset)
        changed = {c:r if c in y else dict(r,y=1-r["y"]) for c,r in rows.items()}
        assert split({f:folds[f]}, changed)[f]==y
        seal(RUN/f"fit{f}.json", y)
        proofs[f] = dict(n=len(y), training=fp(y), flipped_held_identical=True)
    seal(OUT/"P1_ROLES.json",proofs)
