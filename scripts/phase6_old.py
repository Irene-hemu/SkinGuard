"""Recover and audit Phase 4 state-specific heads without outer outcomes."""
from pathlib import Path
import numpy as np

from phase4_value import profiles, csv_rows
from phase6_history import PRIVATE, REPORT, ROOT, LOCK_NAME
from phase6_prepare import fingerprint, inputs
from skinguard.data import load_json, write_json
from skinguard.phase3_monet import MONET
from skinguard.phase4_development import main_budget
from skinguard.phase4_value import order
from skinguard.runtime import SECOND


def main():
    cohort = inputs(ROOT, load_json(Path("phase4") / LOCK_NAME))
    bank = load_json(ROOT / "phase4/nested_monet.json")
    folds = load_json(ROOT / "phase4/nested_predictions.json")["folds"]
    saved, rows = {}, []
    for f, data in folds.items():
        fit = {c: r for c, r in data["risk_oof"].items() if not r["base"]}
        observed = {c: {SECOND: r["second"], MONET: bank[c]} for c, r in fit.items()}
        y = {c: cohort[c]["y"] for c in fit}
        test = {c: r for c, r in data["outer_hold"].items() if not r["base"]}
        base = {c: r["p"] for c, r in test.items()}
        k, _ = main_budget(len(base))
        saved[f] = {}
        for name in ("R0", "R1", "R2", "R3"):
            model = profiles()[name].fit(fit, observed, y)
            empty = {c: model.predict(r, [{}])[0] for c, r in test.items()}
            error = max(abs(empty[c] - base[c]) for c in base)
            changed = len(set(order(empty)[:k]) - set(order(base)[:k]))
            saved[f][name] = {}
            for mask in model.heads or [()]:
                state = "F" + ("D" if SECOND in mask else "") + ("M" if MONET in mask else "")
                ids = [c for c in fit if all(observed[c][t] is not None for t in mask)]
                params = dict(ids=ids, inner=[data["inner_fold_by_id"][c] for c in ids],
                              features=["raw_F_logit"] + (["D_probability", "raw_D_logit"] if SECOND in mask else [])
                              + ([f"M{i}" for i in range(12)] if MONET in mask else []))
                if name == "R0":
                    params = dict(features=["F_probability"], ids=[], mode="identity")
                else:
                    scale, lr = model.heads[mask].steps
                    params.update(mean=scale[1].mean_.tolist(), scale=scale[1].scale_.tolist(),
                                  beta=lr[1].coef_[0].tolist(), intercept=float(lr[1].intercept_[0]),
                                  C=lr[1].C, solver=lr[1].solver, penalty="L2")
                saved[f][name][state] = params
                scores = []
                for c in ids:
                    obs = {t: observed[c][t] for t in mask}
                    reverse = dict(reversed(list(obs.items())))
                    a, b = model.predict(fit[c], [obs, reverse])
                    assert np.isfinite(a) and abs(a-b) < 1e-10
                    scores.append(a)
                rows.append(dict(fold=f, profile=name, state=state, fit_n=len(params["ids"]),
                                 events=sum(y[c] for c in params["ids"]), support=len(ids),
                                 train_min=min(scores), train_max=max(scores), empty_max_delta=error,
                                 empty_queue_changes=changed, model_sha=fingerprint(params)))
    write_json(PRIVATE / "old_heads.json", saved)
    csv_rows(REPORT / "old_heads.csv", rows)
    print([(r["fold"], r["empty_max_delta"], r["empty_queue_changes"]) for r in rows
           if r["profile"] == "R3" and r["state"] == "F"])


if __name__ == "__main__":
    main()
