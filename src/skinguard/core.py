"""Executable, model-free invariants for the SkinGuard implementation plan.

This module has no network, model, clinical-diagnosis, or fabricated-result code.
True labels are accepted only by evaluate_selection(). The primary budget is
extra per-image-view visual forwards, not API-call count or vendor prices.
Tool/retrieval attempt caps independently bound zero-forward evidence calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence


ACTIONS = (
    "predict_second_model",
    "stability_probe",
    "lesion_crop_probe",
    "retrieve_evidence",
    "stop",
)
DEFAULT_ACTION_COSTS = {
    "predict_second_model": 1,
    "stability_probe": 3,
    "lesion_crop_probe": 1,
    "retrieve_evidence": 0,
    "stop": 0,
}


class BudgetExceeded(ValueError):
    """The action cannot fit after accounting for all outstanding reservations."""


class ReplayConflict(ValueError):
    """An idempotency key was reused with different arguments or a new outcome."""


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValueError(f"{field} must be a nonempty string of at most 160 characters")
    return value


def _probability(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{field} must be a finite number in [0, 1]") from None
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    return number


def _nonnegative_int(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class FrozenPrediction:
    """Immutable initial result. A failed inference has no class or probability."""

    case_id: str
    p_malignant: float | None
    base_prediction: int | None
    prediction_status: str

    def __post_init__(self) -> None:
        _identifier(self.case_id, "case_id")
        if self.prediction_status == "ok":
            _probability(self.p_malignant, "p_malignant")
            if type(self.base_prediction) is not int or self.base_prediction not in (0, 1):
                raise ValueError("Successful inference requires base_prediction 0 or 1")
        elif self.prediction_status in ("failed", "unavailable"):
            if self.p_malignant is not None or self.base_prediction is not None:
                raise ValueError("Failed/unavailable inference must not fabricate a prediction")
        else:
            raise ValueError("Unknown prediction_status")


def freeze_prediction(
    case_id: str,
    p_malignant: float | None,
    *,
    threshold: float,
    prediction_status: str = "ok",
) -> FrozenPrediction:
    """Use the previously frozen threshold; subsequent audit tools cannot change it."""
    threshold = _probability(threshold, "threshold")
    if prediction_status == "ok":
        probability = _probability(p_malignant, "p_malignant")
        return FrozenPrediction(case_id, probability, int(probability >= threshold), "ok")
    return FrozenPrediction(case_id, p_malignant, None, prediction_status)


def _prediction_index(predictions: Sequence[FrozenPrediction]) -> dict[str, FrozenPrediction]:
    index = {prediction.case_id: prediction for prediction in predictions}
    if len(index) != len(predictions):
        raise ValueError("Duplicate case_id in frozen predictions")
    return index


def stable_tie_key(case_id: str, salt: str = "SkinGuard-reference-v1") -> str:
    """Independent of Python hash randomization, input order, and true labels."""
    return hashlib.sha256((salt + "\0" + case_id).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RankedCase:
    case_id: str
    risk_score: float
    score_source: str
    tie_key: str


def rank_negative_pool(
    predictions: Sequence[FrozenPrediction],
    risk_scores: Mapping[str, float],
    *,
    salt: str = "SkinGuard-reference-v1",
) -> tuple[RankedCase, ...]:
    """Rank only successful, initially negative cases; never revise initial classes.

    Missing audit scores explicitly fall back to the initial malignancy score.
    Unknown IDs or invalid supplied scores are rejected rather than silently used.
    """
    index = _prediction_index(predictions)
    if set(risk_scores) - set(index):
        raise ValueError("Risk scores contain unknown case IDs")
    checked_scores = {key: _probability(value, "risk_score") for key, value in risk_scores.items()}
    ranked = []
    for prediction in predictions:
        if prediction.prediction_status != "ok" or prediction.base_prediction != 0:
            continue
        if prediction.case_id in checked_scores:
            score = checked_scores[prediction.case_id]
            source = "audit_score"
        else:
            score = float(prediction.p_malignant)
            source = "base_probability_fallback"
        ranked.append(RankedCase(prediction.case_id, score, source, stable_tie_key(prediction.case_id, salt)))
    return tuple(sorted(ranked, key=lambda item: (-item.risk_score, item.tie_key)))


def select_top_k(
    predictions: Sequence[FrozenPrediction],
    risk_scores: Mapping[str, float],
    k: int,
    *,
    salt: str = "SkinGuard-reference-v1",
) -> tuple[str, ...]:
    _nonnegative_int(k, "k")
    return tuple(item.case_id for item in rank_negative_pool(predictions, risk_scores, salt=salt)[:k])


def evaluate_selection(
    predictions: Sequence[FrozenPrediction],
    selected_case_ids: Sequence[str],
    labels: Mapping[str, int],
) -> dict[str, Any]:
    """Offline evaluation only. Labels must cover the entire frozen cohort.

    Capturing a false negative means placing it in the review queue. It does not
    imply that a human corrected the prediction. Unscored malignant cases are
    reported separately: they are neither initial negatives nor silently benign.
    """
    index = _prediction_index(predictions)
    if set(labels) != set(index):
        raise ValueError("Evaluation labels must match the full frozen cohort exactly")
    if any(type(value) is not int or value not in (0, 1) for value in labels.values()):
        raise ValueError("Evaluation labels must be integers 0 or 1")
    if len(set(selected_case_ids)) != len(selected_case_ids):
        raise ValueError("Review queue contains duplicates")
    negatives = {key for key, value in index.items() if value.prediction_status == "ok" and value.base_prediction == 0}
    if not set(selected_case_ids) <= negatives:
        raise ValueError("Review queue must be a subset of the initial negative pool")
    initial_fns = {key for key in negatives if labels[key] == 1}
    captured = initial_fns.intersection(selected_case_ids)
    residual = len(initial_fns) - len(captured)
    all_malignant = sum(labels.values())
    unscored = {key for key, value in index.items() if value.prediction_status != "ok"}
    unscored_malignant = sum(labels[key] for key in unscored)
    evaluable_malignant = all_malignant - unscored_malignant

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "cohort_count": len(index),
        "initial_negative_count": len(negatives),
        "all_malignant_count": all_malignant,
        "evaluable_malignant_count": evaluable_malignant,
        "initial_fn_count": len(initial_fns),
        "review_count": len(selected_case_ids),
        "captured_fn_count": len(captured),
        "residual_fn_count": residual,
        "unscored_count": len(unscored),
        "unscored_malignant_count": unscored_malignant,
        "complete_inference": not unscored,
        "fn_capture_at_k": ratio(len(captured), len(initial_fns)),
        "residual_fn_over_all_malignant": ratio(residual, all_malignant),
        "residual_fn_over_evaluable_malignant": ratio(residual, evaluable_malignant),
        "unscored_malignant_over_all_malignant": ratio(unscored_malignant, all_malignant),
        "residual_fn_over_initial_fn": ratio(residual, len(initial_fns)),
        "review_yield": ratio(len(captured), len(selected_case_ids)),
    }


@dataclass(frozen=True)
class ActionReceipt:
    request_id: str
    case_id: str
    action_id: str
    cost_units: int
    branch_id: str = "root"
    state: str = "reserved"
    executed: bool | None = None
    success: bool | None = None
    completion_order: int | None = None


class BudgetLedger:
    """Thread-safe reservation ledger with idempotent completion and replay.

    An executed visual probe consumes its reserved forward tariff even if it
    failed. A pre-execution cancellation releases the visual reservation, but
    still counts toward the attempt caps. Idempotent replay costs nothing extra.
    LLM requests, tokens, GPU time and vendor bills require separate production
    ledgers; this reference does not pretend to implement those dimensions.
    """

    def __init__(self, B_visual_forwards: int = 3, action_costs: Mapping[str, int] | None = None,
                 *, max_tool_calls: int = 6, max_retrieval_calls: int = 1):
        self.B_visual_forwards = _nonnegative_int(B_visual_forwards, "B_visual_forwards")
        self.max_tool_calls = _nonnegative_int(max_tool_calls, "max_tool_calls")
        self.max_retrieval_calls = _nonnegative_int(max_retrieval_calls, "max_retrieval_calls")
        costs = dict(DEFAULT_ACTION_COSTS if action_costs is None else action_costs)
        if set(costs) != set(ACTIONS):
            raise ValueError("Tariff must define every supported action exactly once")
        for name, cost in costs.items():
            _nonnegative_int(cost, f"cost:{name}")
            if name not in ("stop", "retrieve_evidence") and cost == 0:
                raise ValueError("Visual tools require a positive forward tariff")
        if costs["stop"] != 0:
            raise ValueError("The stop control action has a zero tariff")
        self._costs = costs
        self._receipts: dict[str, ActionReceipt] = {}
        self._lock = threading.RLock()
        self._completion_counter = 0

    @property
    def spent_units(self) -> int:
        with self._lock:
            return sum(item.cost_units for item in self._receipts.values() if item.executed is True)

    @property
    def reserved_units(self) -> int:
        with self._lock:
            return sum(item.cost_units for item in self._receipts.values() if item.state == "reserved")

    @property
    def available_units(self) -> int:
        with self._lock:
            return self.B_visual_forwards - self.spent_units - self.reserved_units

    @property
    def tool_call_count(self) -> int:
        """Unique accepted non-stop attempts, including outstanding/cancelled ones."""
        with self._lock:
            return sum(item.action_id != "stop" for item in self._receipts.values())

    @property
    def retrieval_call_count(self) -> int:
        with self._lock:
            return sum(item.action_id == "retrieve_evidence" for item in self._receipts.values())

    def can_reserve(self, action_id: str) -> bool:
        cost = self.tariff(action_id)
        with self._lock:
            if action_id == "stop":
                return True
            return (cost <= self.available_units and self.tool_call_count < self.max_tool_calls
                    and (action_id != "retrieve_evidence" or self.retrieval_call_count < self.max_retrieval_calls))

    def tariff(self, action_id: str) -> int:
        if action_id not in ACTIONS:
            raise ValueError("Unknown action_id")
        return self._costs[action_id]

    def receipts(self) -> tuple[ActionReceipt, ...]:
        with self._lock:
            return tuple(self._receipts.values())

    def receipt(self, request_id: str) -> ActionReceipt | None:
        with self._lock:
            return self._receipts.get(request_id)

    def reserve(self, request_id: str, case_id: str, action_id: str, *, branch_id: str = "root") -> ActionReceipt:
        _identifier(request_id, "request_id")
        _identifier(case_id, "case_id")
        _identifier(branch_id, "branch_id")
        cost = self.tariff(action_id)
        with self._lock:
            prior = self._receipts.get(request_id)
            if prior is not None:
                if (prior.case_id, prior.action_id, prior.cost_units, prior.branch_id) != (case_id, action_id, cost, branch_id):
                    raise ReplayConflict("Request ID was reused for a different action or case")
                return prior
            if not self.can_reserve(action_id):
                raise BudgetExceeded("Visual-forward budget or tool/retrieval attempt cap exceeded")
            receipt = ActionReceipt(request_id, case_id, action_id, cost, branch_id=branch_id)
            self._receipts[request_id] = receipt
            return receipt

    def complete(self, request_id: str, *, executed: bool, success: bool) -> ActionReceipt:
        if type(executed) is not bool or type(success) is not bool:
            raise ValueError("Execution and success must be explicit booleans")
        with self._lock:
            prior = self._receipts.get(request_id)
            if prior is None:
                raise ValueError("Cannot complete an unreserved request")
            if success and not executed and prior.action_id != "stop":
                raise ValueError("Nonexecuted evidence tools cannot report success")
            if prior.state != "reserved":
                if (prior.executed, prior.success) != (executed, success):
                    raise ReplayConflict("Completion replay conflicts with the recorded outcome")
                return prior
            self._completion_counter += 1
            state = "succeeded" if success else ("failed" if executed else "cancelled")
            completed = replace(prior, state=state, executed=executed, success=success,
                                completion_order=self._completion_counter)
            self._receipts[request_id] = completed
            return completed


_PROTECTED_BRANCH_KEYS = {
    "case_id", "p_malignant", "base_prediction", "prediction_status", "labels",
    "label", "diagnosis", "skinreference", "skin_reference", "ground_truth",
}


def _assert_no_protected_patch(value: Any) -> None:
    if isinstance(value, Mapping):
        if set(value).intersection(_PROTECTED_BRANCH_KEYS):
            raise ValueError("Manual branch cannot modify frozen prediction or evaluation fields")
        for child in value.values():
            _assert_no_protected_patch(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_no_protected_patch(child)


class RunBranch:
    """Manual changes fork a new revision; derived results are invalidated.

    Original images/artifact references and initial predictions are retained.
    The ledger is deliberately shared, so branching never refunds historical cost.
    """

    def __init__(self, predictions: Sequence[FrozenPrediction], ledger: BudgetLedger,
                 original_artifacts: Mapping[str, Any], *, branch_id: str = "root"):
        _prediction_index(predictions)
        self._predictions = tuple(predictions)
        self.ledger = ledger
        self.branch_id = branch_id
        self.parent_branch_id: str | None = None
        self._original = copy.deepcopy(dict(original_artifacts))
        self._derived: dict[str, Any] = {}
        self._manual_patch: dict[str, Any] = {}
        self._fork_count = 0

    @property
    def predictions(self) -> tuple[FrozenPrediction, ...]:
        return self._predictions

    @property
    def original_artifacts(self) -> dict[str, Any]:
        return copy.deepcopy(self._original)

    @property
    def derived_artifacts(self) -> dict[str, Any]:
        return copy.deepcopy(self._derived)

    @property
    def manual_patch(self) -> dict[str, Any]:
        return copy.deepcopy(self._manual_patch)

    def record_derived(self, name: str, value: Any) -> None:
        self._derived[_identifier(name, "artifact_name")] = copy.deepcopy(value)

    def reserve(self, request_id: str, case_id: str, action_id: str) -> ActionReceipt:
        if case_id not in {item.case_id for item in self.predictions}:
            raise ValueError("Unknown case in branch")
        return self.ledger.reserve(request_id, case_id, action_id, branch_id=self.branch_id)

    def runtime_context(self, raw: Mapping[str, Any], *, available_actions: Iterable[str] = ACTIONS) -> dict[str, Any]:
        initial = {item.case_id: item for item in self.predictions}.get(raw.get("case_id"))
        if initial is None:
            raise ValueError("Unknown case in branch")
        # Take frozen initial values from this branch, never from a mutable row.
        frozen_raw = dict(raw)
        frozen_raw.update({"p_malignant": initial.p_malignant,
                           "base_prediction": initial.base_prediction,
                           "prediction_status": initial.prediction_status})
        return build_runtime_context(frozen_raw, self.ledger, available_actions=available_actions,
                                     branch_id=self.branch_id)

    def fork(self, manual_patch: Mapping[str, Any]) -> "RunBranch":
        _assert_no_protected_patch(manual_patch)
        self._fork_count += 1
        child = RunBranch(self.predictions, self.ledger, self._original,
                          branch_id=f"{self.branch_id}.{self._fork_count}")
        child.parent_branch_id = self.branch_id
        child._manual_patch = copy.deepcopy(dict(manual_patch))
        return child


_METRIC_BOUNDS = {
    "p_malignant": (0, 1), "delta_p": (-1, 1), "std_p": (0, 1),
    "flip_fraction": (0, 1), "coverage_fraction": (0, 1), "quality_score": (0, 1),
}
_QUALITY_FLAGS = {
    "blur", "low_resolution", "clipped_boundary", "underexposure",
    "overexposure", "artifact", "unknown",
}


def build_runtime_context(
    raw: Mapping[str, Any],
    ledger: BudgetLedger,
    *,
    available_actions: Iterable[str] = ACTIONS,
    branch_id: str = "root",
) -> dict[str, Any]:
    """Project only an explicit whitelist, including whitelisted nested values.

    An observation is visible only after this case's matching ledger request
    actually executed and completed. Merely being in a cached result dictionary
    or claiming observed=True does not make it visible. No free-form summaries,
    ground-truth labels, diagnosis, reference skin groups, or eval keys pass through.
    """
    prediction = FrozenPrediction(
        raw.get("case_id"), raw.get("p_malignant"), raw.get("base_prediction"),
        raw.get("prediction_status"),
    )
    available = set(available_actions)
    if available - set(ACTIONS):
        raise ValueError("Unknown registered action")
    available.add("stop")
    context: dict[str, Any] = {
        "case_id": prediction.case_id,
        "p_malignant": prediction.p_malignant,
        "base_prediction": prediction.base_prediction,
        "prediction_status": prediction.prediction_status,
        "observed_results": [],
    }
    observations = raw.get("observed_results", [])
    if not isinstance(observations, (list, tuple)):
        observations = []
    accepted = []
    seen_requests: set[str] = set()
    for result in observations:
        if not isinstance(result, Mapping) or not isinstance(result.get("request_id"), str):
            continue
        receipt = ledger.receipt(result["request_id"])
        if receipt is None or receipt.request_id in seen_requests:
            continue
        if receipt.case_id != prediction.case_id or receipt.branch_id != branch_id or result.get("action_id") != receipt.action_id:
            continue
        if receipt.state not in ("succeeded", "failed") or receipt.executed is not True:
            continue
        seen_requests.add(receipt.request_id)
        clean: dict[str, Any] = {
            "request_id": receipt.request_id, "action_id": receipt.action_id,
            "status": receipt.state,
        }
        if receipt.success:
            metrics = result.get("metrics", {})
            if isinstance(metrics, Mapping):
                clean_metrics = {}
                for key, (lower, upper) in _METRIC_BOUNDS.items():
                    value = metrics.get(key)
                    if type(value) in (int, float) and lower <= value <= upper and math.isfinite(value):
                        clean_metrics[key] = float(value)
                for key in ("n_views", "flip_count"):
                    if type(metrics.get(key)) is int and metrics[key] >= 0:
                        clean_metrics[key] = metrics[key]
                if clean_metrics:
                    clean["metrics"] = clean_metrics
            flags = result.get("quality_flags", [])
            if isinstance(flags, (list, tuple)):
                cleaned_flags = sorted({flag for flag in flags if isinstance(flag, str) and flag in _QUALITY_FLAGS})
                if cleaned_flags:
                    clean["quality_flags"] = cleaned_flags
            evidence = result.get("evidence_ids", [])
            if isinstance(evidence, (list, tuple)):
                safe_ids = [item for item in evidence if isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", item)]
                if safe_ids:
                    clean["evidence_ids"] = list(dict.fromkeys(safe_ids))[:10]
        accepted.append((receipt.completion_order, clean))
    context["observed_results"] = [clean for _, clean in sorted(accepted, key=lambda item: item[0])]
    # A derived score must name its observation dependencies. An empty list means
    # it used initial observable data only. Missing provenance does not justify
    # exposing a score that could have been computed from hidden cached outputs.
    dependencies = raw.get("risk_score_dependencies")
    if ("risk_score" in raw and isinstance(dependencies, (list, tuple))
            and all(isinstance(item, str) for item in dependencies)
            and set(dependencies) <= seen_requests):
        context["risk_score"] = _probability(raw["risk_score"], "risk_score")
    used = {item.action_id for item in ledger.receipts() if item.case_id == prediction.case_id and item.branch_id == branch_id}
    context["remaining_budget"] = ledger.available_units
    context["remaining_tool_calls"] = ledger.max_tool_calls - ledger.tool_call_count
    context["remaining_retrieval_calls"] = ledger.max_retrieval_calls - ledger.retrieval_call_count
    if prediction.prediction_status != "ok" or prediction.base_prediction != 0:
        context["allowed_actions"] = ["stop"]
    else:
        context["allowed_actions"] = [name for name in ACTIONS if name in available and (
            name == "stop" or (name not in used and ledger.can_reserve(name))
        )]
    return context


def deterministic_fallback(context: Mapping[str, Any]) -> str:
    """A conservative, reproducible policy using only observed, whitelisted fields."""
    allowed = set(context.get("allowed_actions", ())).intersection(ACTIONS)
    if context.get("prediction_status") != "ok" or context.get("base_prediction") != 0:
        return "stop"
    flags = set()
    disagreement = False
    for observation in context.get("observed_results", ()):
        if not isinstance(observation, Mapping) or observation.get("status") != "succeeded":
            continue
        flags.update(observation.get("quality_flags", ()))
        second_probability = observation.get("metrics", {}).get("p_malignant")
        if observation.get("action_id") == "predict_second_model" and second_probability is not None:
            disagreement = abs(second_probability - context["p_malignant"]) >= 0.25
    priority = []
    if "clipped_boundary" in flags:
        priority.append("lesion_crop_probe")
    if disagreement:
        priority.append("stability_probe")
    priority.extend(("predict_second_model", "stability_probe", "lesion_crop_probe", "retrieve_evidence"))
    return next((action for action in priority if action in allowed), "stop")


@dataclass(frozen=True)
class ActionDecision:
    case_id: str
    action_id: str
    used_fallback: bool
    reason_code: str


def choose_action(llm_json: str, context: Mapping[str, Any]) -> ActionDecision:
    """Validate a two-field LLM action; invalid output never executes directly.

    The caller must still reserve the chosen action atomically immediately before
    execution, because another worker may have consumed budget since this context.
    """
    def fallback(reason: str) -> ActionDecision:
        return ActionDecision(context["case_id"], deterministic_fallback(context), True, reason)

    if not isinstance(llm_json, str) or len(llm_json) > 4096:
        return fallback("invalid_json")

    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject_nonfinite_constant(value):
        raise ValueError(f"Non-JSON numeric constant: {value}")

    try:
        payload = json.loads(llm_json, object_pairs_hook=reject_duplicate_keys,
                             parse_constant=reject_nonfinite_constant)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return fallback("invalid_json")
    if not isinstance(payload, dict) or set(payload) != {"case_id", "action_id"}:
        return fallback("invalid_schema")
    if payload["case_id"] != context["case_id"]:
        return fallback("unknown_case")
    if payload["action_id"] not in ACTIONS:
        return fallback("unknown_action")
    if payload["action_id"] not in context.get("allowed_actions", ()):
        return fallback("action_unavailable")
    return ActionDecision(context["case_id"], payload["action_id"], False, "validated")
