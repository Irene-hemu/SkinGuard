"""Validate preparation receipts and lock the pre-evaluation design."""
from pathlib import Path

from phase6_history import PRIVATE, REPORT, ROOT
from phase6_prepare import audit
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import verify_roles


def verify_inner(cohort, folds):
    receipt = load_json(REPORT / "inner_receipt.json")
    for name, expected in receipt["hashes"].items():
        assert digest((PRIVATE / name).read_bytes()) == expected
    plans = load_json(PRIVATE / "inner.json")
    logs = load_json(PRIVATE / "roles.json")
    assert len(plans) == 16 and len(logs) == 64
    bank = load_json(PRIVATE / "bank.json")
    eligible = load_json(PRIVATE / "eligible.json")
    assert all((v is not None) == eligible[c] for c, v in bank.items())
    for key, plan in plans.items():
        f, i = key.split("-")
        source = folds[f]
        val = {c for c, j in source["inner_fold_by_id"].items() if j == int(i)}
        assert plan["outer_hold"] == {c: source["risk_oof"][c] for c in val}
        assert plan["risk_oof"].keys() == source["risk_oof"].keys() - val
        scored = []
        for log in (r for r in logs if r["key"] == key):
            roles = log["roles"]
            assert set(roles["outer"]) == source["outer_hold"].keys()
            assert set(roles["validation"]) == val
            assert set().union(*roles.values()) == cohort.keys()
            verify_roles({role: [cohort[c] for c in ids] for role, ids in roles.items()})
            scored.extend(roles["score"])
            for c in roles["score"]:
                row = plan["risk_oof"][c]
                assert row["base"] == int(row["p"] >= log["base"]["threshold"])
                assert row["base"] or c in bank
        assert sorted(scored) == sorted(plan["risk_oof"])


def main():
    verify_inner(*audit())
    spec = Path("phase6/SkinGuard_Phase6_P0_Implementation.md")
    files = [spec, Path("phase4/experiment_lock.json"), Path("phase4/policies/diverse_window.json"),
             Path("phase5/mechanism_lock.json"), REPORT / "data_audit.json", REPORT / "inner_receipt.json",
             REPORT / "old_heads.csv", REPORT / "P0_HISTORICAL_REPLAY.csv", PRIVATE / "old_heads.json"]
    lock = dict(
        inputs={str(p): digest(p.read_bytes()) for p in files},
        scope="PAD expanded development only. Apply sections 2-6 of hashed specification in full.",
        seeds=load_json(Path("phase4/experiment_lock.json"))["random_seeds"],
        seed_rule="Use Phase4 historical seeds for B04/09/14/22 and HA before any random run. "
                  "Unused history_lock seed proposal superseded. Random(seed+1000*outer+10000*(inner+1)), outer-only inner=-1.",
        bootstrap=dict(seed=20261213, replicates=2200, method="within fold component, skip zero denominator"),
        epsilon=1e-6, order_atol=1e-8, bins=[0,.2,.4,.6,.8,1],
        models=dict(old="original R3 including empty head, comparator only",
                    ref="same nonempty heads, exact F on empty, default fallback if eligible",
                    base="F only, diagnostic", avg="mean available probabilities incl M ridge C=.1",
                    ridge="state standardized logits F,D and raw M. C=.01,.1,1",
                    shared="offset logit F, gated standardized D logit and M, C=.1",
                    residual="offset logit F, gated raw D-F logit difference and standardized M, C=.1"),
        weights="shared/residual uniform per case over available states, no free intercept, original calibration",
        selection="Inner fixed B06/B19 old traces equal pooled FN capture, then dynamic B06/B19, "
                  "then lower mean weighted Brier, higher AP, fewer coefficients, lexical id. "
                  "G2 and G3 vs original old per track incl -0.025 capture, +0.005 Brier, -0.02 AP. "
                  "Prefer eligible ref unless >=.025 fixed gain or >=.002 Brier reduction on both "
                  "fixed tracks without capture loss and fewer parameters. No outer selection.",
        calibration="absolute gap >.05 and paired component CI excludes zero, n>=30 and >=5 per class",
        policy="B00-B23 per section 3.2. Phase4 tie(case), D then M. Fixed case-major. "
               "Boundary absolute gap at K then rank. VOI Phase4 nearest24 shrink12, "
               "maximize even if nonpositive to fill budget. Random uniform legal pairs. "
               "Phase5 window visible full precision threshold .10, B22 sample slots then tool uniformly, "
               "B23 first slots M before D. B21 local panels only.",
        primary="B06 vs B03, B19, B11 and F. H* vs old B06/B19 fixed and dynamic. Both strong controls retained.",
        curves=[0,.25,.5,.75,1], snapshots="0, halfway and final actual trace",
        exploration="section 7, max 4 substantive rounds and 6h heavy runs, stop direction after two nulls")
    assert lock["seeds"] == list(range(20))
    path = REPORT / "protocol_lock.json"
    if path.exists() and load_json(path) != lock:
        raise ValueError("Registration mismatch")
    write_json(path, lock)
    print(digest(path.read_bytes()))


if __name__ == "__main__":
    main()
