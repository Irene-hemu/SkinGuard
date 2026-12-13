"""Materialize the private Phase 4 split assignments and aggregate proof."""
import argparse
from collections import Counter
from pathlib import Path

from skinguard.data import digest, load_json, write_json
from skinguard.phase4_development import DEV_ROLES, group_folds, main_budget, verify_roles


def main(root, out):
    state_path = out / "state.json"
    if state_path.is_file():
        state = load_json(state_path)
        if state["active_gate"] not in {"P4-0", "P4-1", "P4-2"}:
            raise ValueError("Return to the registered development gate before replacing splits")
    roles = {name: load_json(root / "data/truth" / f"{name}.json") for name in DEV_ROLES}
    verify_roles(roles)
    assignments = load_json(root / "data/split_manifest.json")
    predicted = {row["id"]: row["base"]
                 for row in load_json(root / "models/predictions.json")["cases"]
                 if row["split"] in DEV_ROLES}
    for role, rows in roles.items():
        expected = {case for case, split in assignments.items() if split == role}
        if {row["id"] for row in rows} != expected or not expected <= predicted.keys():
            raise ValueError(f"Assignment, truth and frozen predictions differ in {role}")
    roles_by_id = {row["id"]: role for role, rows in roles.items() for row in rows}
    if len(roles_by_id) != 1512:
        raise ValueError("Unexpected development universe size")
    risk = roles["riskfit"]
    outcome = {r["id"]: int(predicted[r["id"]] == 0 and r["y"] == 1) for r in risk}
    folds = group_folds(risk, outcome)
    private = root / "phase4" / "split_manifest.json"
    write_json(private, {"role_by_id": roles_by_id, "risk_fold_by_id": folds})
    private.chmod(0o600)

    def counts(rows):
        y = Counter((predicted[r["id"]], r["y"]) for r in rows)
        negatives = y[0, 0] + y[0, 1]
        k, b = main_budget(negatives)
        return {"registered": len(rows), "patients": len({r["patient"] for r in rows}),
                "components": len({r["cluster"] for r in rows}), "malignant": sum(r["y"] for r in rows),
                "initial_negative": negatives, "initial_fn": y[0, 1], "unscored": y[None, 0] + y[None, 1],
                "k": k, "b": b}

    report = {"stage": "cheap_frozen_heads_screen", "new_outer_oof_on_all_1512": False,
              "split_sha256": digest(private.read_bytes()), "roles": {role: counts(rows) for role, rows in roles.items()},
              "risk_folds": {str(fold): counts([r for r in risk if folds[r["id"]] == fold])
                             for fold in sorted(set(folds.values()))},
              "overlap_checks": ["id", "patient", "historical connected component"],
              "training_provenance": {"frozen_heads": ["base_train", "base_calibration"],
                                      "new_risk_models": ["other riskfit folds"],
                                      "held_development_comparison": "policy_validation"},
              "known_risk": "23 historical near-duplicate candidates and acquisition artifacts need manual review",
              "historical_test_truth_opened_by_this_script": False}
    write_json(out / "dev_splits/split_manifest.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(".runtime"))
    parser.add_argument("--out", type=Path, default=Path("phase4"))
    args = parser.parse_args()
    main(args.root, args.out)
