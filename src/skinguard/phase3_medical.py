"""Development-only local chain for explicit, human-directed evidence inspection."""

from .runtime import SECOND, queues
from .store import Problem


CONCEPT_INTENTS = {
    "asymmetry": "asymmetry", "irregular_border": "irregular_border",
    "color_variation": "color_variation", "scale": "scale", "crust": "crust",
    "ulcer": "ulceration", "erythema": "erythema", "pigmented": "pigmentation",
}


def tool_status(root):
    from .phase3_medrag import MedRAG
    from .phase3_monet import available
    return {"monet": available(root), "medrag": MedRAG().manifest()}


def inspect_case(root, case, concept_id, *, synthetic=False, retrieval=True):
    """A reviewer-selected intent can be explored before concepts pass validation."""
    from .phase3_medrag import MedRAG
    from .phase3_monet import run_monet

    if concept_id not in CONCEPT_INTENTS:
        raise Problem("INTENT_NOT_REGISTERED", "该概念没有登记的医学主题", 400)
    if synthetic:
        from .worker import demo_tool
        monet = {"status": "synthetic", "physical_forwards": 0, "concepts": [{
            "concept_id": concept_id, "grade": "unknown", "raw_similarity": .12, "verified": False,
        }]}
        visual = lambda: demo_tool(case, SECOND)
    else:
        from .vision import real_tool
        monet = run_monet(root, case)
        visual = lambda: real_tool(root, case, SECOND)
    concept_is_observed = monet["status"] in {"ok", "synthetic"} and any(
        record["concept_id"] == concept_id for record in monet.get("concepts", [])
    )
    evidence = (MedRAG().retrieve(CONCEPT_INTENTS[concept_id]) if concept_is_observed and retrieval else
                {"status": "source_unavailable" if retrieval else "disabled",
                 "evidence": [], "query_attempts": 0})
    # The comparison keeps the second-model action fixed, even if search fails.
    return {
        "status": "ok", "mode": "synthetic_visual" if synthetic else "real_local",
        "concept_id": concept_id, "observations": [
            {"tool_id": "run_monet", "cost": 1, **monet},
            {"tool_id": "retrieve_medical_evidence", "cost": 0, "retrieval_attempted": evidence.get("query_attempts", 0) > 0,
             "depends_on": ["run_monet"], **evidence},
            {"tool_id": SECOND, "cost": 1, **visual()},
        ],
        "logical_visual_cost": 2, "remote_requests": 0,
        "selection_basis": "reviewer_selected_intent_with_fixed_second_model",
    }


def assign_observations(run, case, result, job_id):
    from .phase2 import observed_score

    def rank():
        ranking = queues(run)
        return next((i for i, row in enumerate(ranking["reviews"] + ranking["remaining"], 1)
                     if row["id"] == case["id"]), None)

    before = rank()
    for item in result["observations"]:
        tool_id = item["tool_id"]
        case["observations"][tool_id] = dict(item, id=f"{job_id}:{tool_id}", action=tool_id)
    observed = case["observations"][SECOND]
    if observed["status"] == "ok":
        # Use the existing direct-DINO comparison for this isolated inspection.
        case["risk"] = observed_score(None, case, "C2")
        case["risk_model"] = "phase3:direct_dino"
    case["medical_inspection"] = {
        "mode": result["mode"], "concept_id": result["concept_id"],
        "before_rank": before, "after_rank": rank(), "retrieval_attempts": int(
            case["observations"]["retrieve_medical_evidence"]["retrieval_attempted"]),
        "local_only": True,
    }


def invalidate(case, excluded):
    for tool_id, observation in case["observations"].items():
        if excluded in observation.get("depends_on", []) and tool_id not in case["excluded"]:
            case["excluded"].append(tool_id)
            case["stale"].append(dict(observation, status="stale"))
