"""Phase 4 real local automation while medical and remote gates are pending."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter, time

from .phase3_medrag import MedRAG
from .phase3_monet import MONET
from .phase4_strong import STRONG_POLICY, boundary_cases, predict_score
from .runtime import CROP, SECOND, tie
from .store import encode, uid

POLICY = "P4-local-engineering"
VISUAL_COSTS = {SECOND: 1, MONET: 1}
STUDY_MODE = "real_local_unreviewed_engineering"
RISK_VERSION = "direct-dino-frozen-scores-v1"


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    case_token: str
    visible_observation_refs: tuple[str, ...]
    uncertainty: str
    query_intent: str
    modality: str
    allowed_check_candidates: tuple[str, ...]


@dataclass(frozen=True)
class MedicalEvidence:
    evidence_id: str
    source_id: str
    title: str
    section: str
    locator: str
    source_version: str
    supported_question: str
    applicability: str
    limitations: str
    review_status: str
    excerpt: str


@dataclass(frozen=True)
class AllowedAction:
    action_id: str
    case_token: str
    tool: str
    input_version: str
    reason_code: str
    required_observations: tuple[str, ...]
    cost: int
    availability: str
    risk_model_version: str


@dataclass(frozen=True)
class ObservationReceipt:
    status: str
    cost: int
    tool: str
    actual_value: dict
    provenance: str | dict
    input_version: str
    timestamp: float


def seen(case):
    return {tool: item for tool, item in case["observations"].items()
            if item["status"] == "ok" and tool not in case["excluded"]}


def allowed_checks(case, remaining, *, monet=True):
    if case["base"] != 0 or case.get("modality", "clinical_photo") != "clinical_photo":
        return []
    observations = case["observations"]
    references = tuple(sorted(item.get("id", tool) for tool, item in seen(case).items()))
    input_version = sha256(encode([case["id"], case.get("image_version"), references,
                                  sorted(case["excluded"]), case.get("roi")]).encode()).hexdigest()
    candidates = []
    for tool, cost in VISUAL_COSTS.items():
        if remaining < cost or tool in observations or (tool == MONET and (not monet or case.get("roi"))):
            continue
        stamp = sha256(encode([input_version, tool]).encode()).hexdigest()[:24]
        reason = "independent_model_score" if tool == SECOND else "additional_unreviewed_numeric_embedding"
        candidates.append(AllowedAction(stamp, case["id"], tool, input_version, reason,
                                        references, cost, "ready", RISK_VERSION))
    return candidates


def make_hypothesis(case, actions=()):
    observations = seen(case)
    quality = case.get("quality", {})
    exposure_alarm = max(quality.get("over", 0), quality.get("under", 0)) > .2
    changed = SECOND in observations and abs(observations[SECOND]["score"] - case["p"]) >= .2
    if exposure_alarm:
        uncertainty, intent = "visible_image_exposure_proxy", "low_image_quality"
    elif changed:
        uncertainty, intent = "numerical_model_disagreement", "general_visible_morphology"
    else:
        uncertainty, intent = "independent_visual_score_uncertainty", "general_visible_morphology"
    refs = tuple(sorted(item.get("id", tool) for tool, item in observations.items()))
    hypothesis_id = sha256(encode([case["id"], refs, uncertainty]).encode()).hexdigest()[:24]
    return Hypothesis(hypothesis_id, case["id"], refs, uncertainty, intent, "clinical_photo",
                      tuple(action.action_id for action in actions))


def validate_choice(decision, candidates, evidence_ids):
    if not isinstance(decision, dict) or set(decision) != {
        "action_id", "evidence_ids", "reason", "expected_observation"
    }:
        raise ValueError("Invalid decision schema")
    if not all(type(decision[field]) is str and 0 < len(decision[field]) <= 200
               for field in ("action_id", "reason", "expected_observation")):
        raise ValueError("Invalid decision strings")
    citations = decision["evidence_ids"]
    if (not isinstance(citations, list) or any(type(entry) is not str for entry in citations)
            or len(set(citations)) != len(citations) or not set(citations) <= evidence_ids):
        raise ValueError("Evidence absent in the current admissible set")
    if decision["action_id"] == "stop":
        return None
    chosen = next((action for action in candidates if action.action_id == decision["action_id"]), None)
    if chosen is None or chosen.availability != "ready":
        raise ValueError("Decision references an unavailable or stale action")
    return chosen


def fetch_evidence(hypothesis, condition="related"):
    if condition == "masked":
        return "masked", [], 0, 0.
    if condition not in {"related", "modality_mismatch"}:
        raise ValueError("Unknown evidence condition")
    start = perf_counter()
    modality = hypothesis.modality if condition == "related" else "histopathology"
    result = MedRAG().retrieve(hypothesis.query_intent, modality, k=5)
    records = [MedicalEvidence(row["evidence_id"], row["source_id"], row["title"], row["section"],
                               row["source_url"], result["corpus_version"], result["query"],
                               row["applicability"], row["limitations"], "pending_two_reviewers", row["excerpt"])
               for row in result["evidence"] if row["citation_status"] == "verified"]
    return result["status"], records, result["query_attempts"], perf_counter() - start


def proposal(case, remaining, *, monet=True, condition="related"):
    actions = allowed_checks(case, remaining, monet=monet)
    hypothesis = make_hypothesis(case, actions)
    status, records, attempts, seconds = (fetch_evidence(hypothesis, condition) if actions
                                          else ("no_legal_action", [], 0, 0.))
    # Until the evidence-to-action mapping has actually passed review, sources
    # are shown for local audit. The numeric engineering action stays explicit.
    candidate = next(iter(actions), None)
    decision = {"action_id": candidate.action_id if candidate else "stop", "evidence_ids": [],
                "reason": candidate.reason_code if candidate else ("budget" if remaining < 1 else "unavailable"),
                "expected_observation": "new numeric image observation" if candidate else "none"}
    choice = validate_choice(decision, actions, set())
    return {"hypothesis": asdict(hypothesis), "candidates": [asdict(action) for action in actions],
            "decision": decision, "chosen": asdict(choice) if choice else None,
            "retrieval": {"status": status, "requests": attempts, "seconds": seconds,
                          "evidence": [asdict(record) for record in records], "adopted": False}}


def options(run, *, monet=True):
    remaining = run["budget"] - run["spent"]
    if remaining < 1 or run["k"] == 0:
        return []
    if run["policy"] == STRONG_POLICY:
        ordered = boundary_cases(run["cases"], run["k"])
        monet = False
    else:
        negative = sorted((c for c in run["cases"] if c["base"] == 0), key=lambda c: (-c["risk"], tie(c["id"])))
        boundary = negative[run["k"] - 1]["risk"]
        ordered = sorted(negative, key=lambda c: (abs(c["risk"] - boundary), tie(c["id"])))
    available = []
    for case in ordered:
        checks = allowed_checks(case, remaining, monet=monet)
        if checks and not case.get("visual_stopped"):
            available.append((case, checks))
    return available


def reserve(run, *, monet=True):
    candidates = options(run, monet=monet)
    if not candidates:
        run["stop_reason"] = ("zero_k" if run["k"] == 0 else "budget"
                              if run["spent"] >= run["budget"] else "no_legal_tools")
        return None
    case, checks = candidates[0]
    selected = checks[0]
    execution = {"id": uid(), "case_id": case["id"], "action": selected.tool,
                 "cost": selected.cost, "phase4_action_id": selected.action_id, "phase4_monet": monet}
    run["execution"] = execution
    run["spent"] += selected.cost
    run["attempts"] += 1
    return execution


@lru_cache(maxsize=8)
def overlay_runtime(root):
    """Reuse immutable historical inputs with all cache misses stored under Phase 4."""
    root = root.resolve()
    private = root / "phase4"
    runtime = private / "tool_runtime"
    runtime.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in ("data", "models", "weights"):
        location = runtime / name
        if not location.is_symlink():
            location.symlink_to(root / name, target_is_directory=True)
    for name, overlay in (("tool_cache", "visual"), ("phase3/monet_observations", "monet")):
        write_cache = private / "tool_cache" / overlay
        write_cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        for historical in (root / name).glob("*.json"):
            target = write_cache / historical.name
            if not target.exists():
                target.symlink_to(historical)
        link = runtime / name
        link.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not link.is_symlink():
            link.symlink_to(write_cache, target_is_directory=True)
    return runtime


def execute(root, run, case, execution, *, condition="related"):
    from .phase3_monet import run_monet
    from .vision import real_tool

    action = execution["action"]
    if run["policy"] == STRONG_POLICY:
        remaining = run["budget"] - run["spent"] + execution["cost"]
        if action != SECOND or not any(check.action_id == execution.get("phase4_action_id")
                                       for check in allowed_checks(case, remaining, monet=False)):
            raise ValueError("Stale comparator action")
        plan = {"decision": {"reason": "r1_boundary"},
                "retrieval": {"status": "comparator_no_retrieval", "requests": 0, "seconds": 0.0,
                              "evidence": [], "adopted": False}}
    elif execution.get("phase4_action_id"):
        remaining = run["budget"] - run["spent"] + execution["cost"]
        plan = proposal(case, remaining, monet=execution["phase4_monet"], condition=condition)
        if not plan["chosen"] or plan["chosen"]["action_id"] != execution["phase4_action_id"]:
            raise ValueError("The reserved choice is stale")
    else:
        if action not in {SECOND, CROP}:
            raise ValueError("Manual action unavailable")
        plan = {"decision": {"reason": "human_override"},
                "retrieval": {"status": "not_attempted", "requests": 0, "evidence": [], "adopted": False}}
    result = run_monet(root, case) if action == MONET else real_tool(root, case, action)
    actual = {name: result[name] for name in ("score", "std", "score_type", "grade") if name in result}
    receipt = ObservationReceipt(result["status"], execution["cost"], action, actual,
                                 result.get("provenance") or result.get("tool_version", "unavailable"),
                                 result.get("image_version") or result.get("input_hash", "unavailable"), time())
    return result | {"phase4_plan": plan, "receipt": asdict(receipt)}


def apply_result(run, case, execution, result, *, strong_heads=None):
    previous = case["risk"]
    case["observations"][execution["action"]] = execution | result
    if run["policy"] == STRONG_POLICY:
        if strong_heads is not None:
            case["risk"] = predict_score(strong_heads, case)
        case["risk_model"] = "r1-boundary-frozen"
    else:
        dino = seen(case).get(SECOND)
        case["risk"] = dino["score"] if dino else case["p"]
        case["risk_model"] = RISK_VERSION
    observation = case["observations"][execution["action"]]
    observation.update(risk_before=previous, risk_after=case["risk"])
    retrieval = observation.get("phase4_plan", {}).get("retrieval", {})
    costs = run.setdefault("phase4_costs", {"physical_forwards": 0, "cache_hits": 0, "rag_queries": 0,
                                           "rag_seconds": 0., "api_requests": 0, "tool_failures": 0})
    costs["physical_forwards"] += result.get("physical_forwards", 0)
    costs["cache_hits"] += int(result.get("cache_hit", False))
    costs["rag_queries"] += retrieval.get("requests", 0)
    costs["rag_seconds"] += retrieval.get("seconds", 0.)
    costs["tool_failures"] += int(result["status"] != "ok")


def protocol_version():
    path = Path(__file__).resolve().parents[2] / "phase4/policies/local_engineering_lock.json"
    return sha256(path.read_bytes()).hexdigest()


def readiness(root):
    import sqlite3
    from .phase2_provider import CANONICAL_LEDGER_ROOT
    from .phase3_monet import available
    from .phase4_remote import read_campaign_budget
    from .phase4_review import RATERS, ReviewStore

    requests = None
    path = CANONICAL_LEDGER_ROOT / "phase2_llm.sqlite"
    if path.is_file():
        try:
            ledger = read_campaign_budget(path)
            requests = {"charged": ledger["charged"], "cap": ledger["request_cap"],
                        "remaining": ledger["remaining"]}
        except (sqlite3.Error, ValueError):
            pass
    store = ReviewStore(root)
    submissions = {kind: sum(store.submission_path(rater, kind).is_file() for rater in RATERS)
                   for kind in ("monet", "medrag")}
    manifest = MedRAG().manifest() or {}
    return {"mode": STUDY_MODE, "monet": available(root), "medrag_version": manifest.get("index_version"),
            "concept_review": "pending_two_reviewers", "evidence_review": "pending_two_reviewers",
            "review_submissions_present": submissions,
            "medical_api": "numeric_window_authorized_medical_review_pending", "ledger": requests,
            "protocol_sha256": protocol_version()}
