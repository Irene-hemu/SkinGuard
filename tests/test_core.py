"""Boundary/failure tests for the reference contract; no third-party packages."""

import dataclasses
import json
import threading
import unittest

from skinguard.core import (
    BudgetExceeded, BudgetLedger, FrozenPrediction, ReplayConflict, RunBranch,
    build_runtime_context, choose_action, deterministic_fallback,
    evaluate_selection, freeze_prediction, rank_negative_pool, select_top_k,
)


def example_predictions():
    return (
        freeze_prediction("a", 0.10, threshold=0.5),
        freeze_prediction("b", 0.30, threshold=0.5),
        freeze_prediction("c", 0.45, threshold=0.5),
        freeze_prediction("positive", 0.9, threshold=0.5),
        freeze_prediction("failed", None, threshold=0.5, prediction_status="failed"),
    )


def runtime_raw():
    return {"case_id": "a", "p_malignant": 0.1, "base_prediction": 0,
            "prediction_status": "ok", "observed_results": []}


class FrozenRankingTests(unittest.TestCase):
    def test_initial_prediction_cannot_be_rewritten(self):
        prediction = example_predictions()[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            prediction.base_prediction = 1

    def test_failed_prediction_cannot_be_fabricated_as_negative(self):
        with self.assertRaises(ValueError):
            FrozenPrediction("a", 0.0, 0, "failed")

    def test_bad_probabilities_and_boolean_labels_are_rejected(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                freeze_prediction("a", value, threshold=0.5)

    def test_positive_and_failure_never_enter_negative_review_pool(self):
        predictions = example_predictions()
        selected = select_top_k(predictions, {"positive": 1, "failed": 1, "a": .8}, 100)
        self.assertEqual(selected, ("a", "c", "b"))
        self.assertEqual(predictions[0].base_prediction, 0)

    def test_hash_tie_break_is_stable_across_order(self):
        predictions = example_predictions()
        scores = {"a": .4, "b": .4, "c": .4}
        self.assertEqual(select_top_k(predictions, scores, 2),
                         select_top_k(tuple(reversed(predictions)), scores, 2))

    def test_missing_audit_score_has_explicit_fallback_source(self):
        ranked = rank_negative_pool(example_predictions(), {})
        self.assertEqual(ranked[0].case_id, "c")
        self.assertTrue(all(item.score_source == "base_probability_fallback" for item in ranked))

    def test_zero_k_and_invalid_inputs(self):
        self.assertEqual(select_top_k(example_predictions(), {}, 0), ())
        for k in (-1, True, 1.5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                select_top_k(example_predictions(), {}, k)
        with self.assertRaises(ValueError):
            select_top_k(example_predictions(), {"missing": .5}, 1)
        with self.assertRaises(ValueError):
            select_top_k(example_predictions() + (example_predictions()[0],), {}, 1)


class EvaluationTests(unittest.TestCase):
    def test_hand_computed_metrics_with_unscored_case(self):
        labels = {"a": 1, "b": 1, "c": 0, "positive": 1, "failed": 1}
        result = evaluate_selection(example_predictions(), ("a", "c"), labels)
        self.assertEqual(result["initial_fn_count"], 2)
        self.assertEqual(result["fn_capture_at_k"], .5)
        self.assertEqual(result["residual_fn_over_all_malignant"], .25)
        self.assertEqual(result["evaluable_malignant_count"], 3)
        self.assertEqual(result["all_malignant_count"], 4)
        self.assertEqual(result["residual_fn_over_evaluable_malignant"], 1 / 3)
        self.assertEqual(result["unscored_malignant_over_all_malignant"], .25)
        self.assertEqual(result["residual_fn_over_initial_fn"], .5)
        self.assertEqual(result["review_yield"], .5)
        self.assertEqual(result["unscored_malignant_count"], 1)
        self.assertFalse(result["complete_inference"])

    def test_zero_denominators_are_null_not_zero(self):
        predictions = (freeze_prediction("a", .1, threshold=.5),)
        result = evaluate_selection(predictions, (), {"a": 0})
        for key in ("fn_capture_at_k", "residual_fn_over_all_malignant",
                    "residual_fn_over_evaluable_malignant", "unscored_malignant_over_all_malignant",
                    "residual_fn_over_initial_fn", "review_yield"):
            self.assertIsNone(result[key])
        self.assertIn('"fn_capture_at_k": null', json.dumps(result))

    def test_no_initial_fn_with_positive_truth_has_defined_overall_zero(self):
        predictions = (freeze_prediction("p", .9, threshold=.5),)
        result = evaluate_selection(predictions, (), {"p": 1})
        self.assertEqual(result["residual_fn_over_all_malignant"], 0.0)
        self.assertIsNone(result["fn_capture_at_k"])

    def test_queue_and_cohort_validation(self):
        labels = {prediction.case_id: 0 for prediction in example_predictions()}
        for queue in (("positive",), ("failed",), ("unknown",), ("a", "a")):
            with self.subTest(queue=queue), self.assertRaises(ValueError):
                evaluate_selection(example_predictions(), queue, labels)
        with self.assertRaises(ValueError):
            evaluate_selection(example_predictions(), (), {"a": 0})

    def test_all_inference_failed_has_no_evaluable_denominator(self):
        predictions = (freeze_prediction("f", None, threshold=.5, prediction_status="failed"),)
        result = evaluate_selection(predictions, (), {"f": 1})
        self.assertEqual(result["all_malignant_count"], 1)
        self.assertEqual(result["evaluable_malignant_count"], 0)
        self.assertIsNone(result["residual_fn_over_evaluable_malignant"])
        self.assertEqual(result["unscored_malignant_over_all_malignant"], 1.0)
        self.assertFalse(result["complete_inference"])


class LedgerTests(unittest.TestCase):
    def test_reservations_prevent_overspending(self):
        ledger = BudgetLedger()
        for number in range(3):
            ledger.reserve(str(number), str(number), "predict_second_model")
        self.assertEqual(ledger.reserved_units, 3)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve("fourth", "a", "lesion_crop_probe")

    def test_executed_failure_still_costs(self):
        ledger = BudgetLedger()
        ledger.reserve("r", "a", "stability_probe")
        receipt = ledger.complete("r", executed=True, success=False)
        self.assertEqual(receipt.state, "failed")
        self.assertEqual((ledger.spent_units, ledger.reserved_units, ledger.available_units), (3, 0, 0))

    def test_preexecution_cancellation_releases_reservation(self):
        ledger = BudgetLedger()
        ledger.reserve("r", "a", "stability_probe")
        ledger.complete("r", executed=False, success=False)
        self.assertEqual((ledger.spent_units, ledger.available_units), (0, 3))

    def test_replay_and_completion_are_idempotent(self):
        ledger = BudgetLedger()
        first = ledger.reserve("r", "a", "predict_second_model")
        self.assertEqual(first, ledger.reserve("r", "a", "predict_second_model"))
        final = ledger.complete("r", executed=True, success=True)
        self.assertEqual(final, ledger.complete("r", executed=True, success=True))
        self.assertEqual(final, ledger.reserve("r", "a", "predict_second_model"))
        self.assertEqual(len(ledger.receipts()), 1)
        self.assertEqual(ledger.spent_units, 1)
        with self.assertRaises(ReplayConflict):
            ledger.complete("r", executed=True, success=False)
        with self.assertRaises(ReplayConflict):
            ledger.reserve("r", "different_case", "predict_second_model")

    def test_retrieval_and_zero_cost_stop_are_both_recorded(self):
        ledger = BudgetLedger()
        ledger.reserve("retrieval", "a", "retrieve_evidence")
        ledger.complete("retrieval", executed=True, success=True)
        ledger.reserve("stop", "a", "stop")
        ledger.complete("stop", executed=False, success=True)
        self.assertEqual([item.action_id for item in ledger.receipts()], ["retrieve_evidence", "stop"])
        self.assertEqual(ledger.spent_units, 0)
        self.assertEqual(ledger.tool_call_count, 1)
        self.assertEqual(ledger.retrieval_call_count, 1)

    def test_parallel_reservations_respect_global_limit(self):
        ledger = BudgetLedger()
        accepted = []
        lock = threading.Lock()

        def attempt(number):
            try:
                ledger.reserve(str(number), "a", "predict_second_model")
                with lock:
                    accepted.append(number)
            except BudgetExceeded:
                pass

        threads = [threading.Thread(target=attempt, args=(number,)) for number in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(accepted), 3)
        self.assertEqual(ledger.available_units, 0)

    def test_unreserved_and_fake_success_completion_rejected(self):
        ledger = BudgetLedger()
        with self.assertRaises(ValueError):
            ledger.complete("missing", executed=True, success=True)
        ledger.reserve("r", "a", "stability_probe")
        with self.assertRaises(ValueError):
            ledger.complete("r", executed=False, success=True)

    def test_stability_is_three_forwards_and_cannot_follow_one_under_budget_three(self):
        ledger = BudgetLedger()
        self.assertEqual(ledger.tariff("stability_probe"), 3)
        ledger.reserve("second", "a", "predict_second_model")
        ledger.complete("second", executed=True, success=True)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve("stability", "a", "stability_probe")
        self.assertTrue(ledger.can_reserve("lesion_crop_probe"))
        self.assertTrue(ledger.can_reserve("retrieve_evidence"))

    def test_zero_forward_retrieval_is_bounded_by_its_own_cap(self):
        ledger = BudgetLedger(B_visual_forwards=0, max_retrieval_calls=1)
        ledger.reserve("r", "a", "retrieve_evidence")
        ledger.complete("r", executed=True, success=False)
        self.assertEqual(ledger.spent_units, 0)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve("r2", "a", "retrieve_evidence")
        # Idempotent replay remains accepted after a quota is exhausted.
        ledger.reserve("r", "a", "retrieve_evidence")
        self.assertEqual(ledger.retrieval_call_count, 1)
        ledger.reserve("stop", "a", "stop")

    def test_tool_attempt_cap_bounds_cancelled_and_zero_forward_attempts(self):
        ledger = BudgetLedger(max_tool_calls=1, max_retrieval_calls=5)
        ledger.reserve("r", "a", "retrieve_evidence")
        ledger.complete("r", executed=False, success=False)
        self.assertEqual(ledger.available_units, 3)
        with self.assertRaises(BudgetExceeded):
            ledger.reserve("r2", "a", "retrieve_evidence")
        with self.assertRaises(BudgetExceeded):
            ledger.reserve("model", "a", "predict_second_model")
        ledger.reserve("stop", "a", "stop")
        self.assertEqual(ledger.tool_call_count, 1)

    def test_batch_of_32_images_has_32_per_image_forward_receipts(self):
        ledger = BudgetLedger(B_visual_forwards=32, max_tool_calls=32)
        # A vectorized backend call still supplies one logical receipt per image.
        for number in range(32):
            ledger.reserve(f"batch-item-{number}", f"case-{number}", "predict_second_model")
        for number in range(32):
            ledger.complete(f"batch-item-{number}", executed=True, success=True)
        self.assertEqual(ledger.spent_units, 32)
        self.assertEqual(ledger.available_units, 0)


class BranchTests(unittest.TestCase):
    def test_branch_invalidates_outputs_but_retains_originals_and_spent_cost(self):
        ledger = BudgetLedger()
        ledger.reserve("r", "a", "predict_second_model")
        ledger.complete("r", executed=True, success=False)
        source = {"image": {"sha256": "unchanged"}}
        parent = RunBranch(example_predictions(), ledger, source)
        parent.record_derived("ranking", ["a", "b"])
        child = parent.fork({"roi": [0.1, 0.1, 0.8, 0.8]})
        self.assertEqual(child.derived_artifacts, {})
        self.assertEqual(parent.derived_artifacts, {"ranking": ["a", "b"]})
        self.assertEqual(child.predictions, parent.predictions)
        self.assertIs(child.ledger, parent.ledger)
        self.assertEqual(child.ledger.spent_units, 1)
        self.assertEqual(child.original_artifacts, source)
        source["image"]["sha256"] = "attempted mutation"
        self.assertEqual(child.original_artifacts["image"]["sha256"], "unchanged")

    def test_branch_cannot_change_initial_prediction_even_nested(self):
        parent = RunBranch(example_predictions(), BudgetLedger(), {})
        with self.assertRaises(ValueError):
            parent.fork({"nested": {"base_prediction": 1}})

    def test_old_branch_observations_do_not_reappear_from_cache(self):
        parent = RunBranch(example_predictions(), BudgetLedger(), {})
        parent.reserve("old", "a", "predict_second_model")
        parent.ledger.complete("old", executed=True, success=True)
        raw = runtime_raw()
        raw["observed_results"] = [{"request_id": "old", "action_id": "predict_second_model",
                                     "metrics": {"p_malignant": .9}}]
        self.assertEqual(len(parent.runtime_context(raw)["observed_results"]), 1)
        child = parent.fork({"roi": [0, 0, .9, .9]})
        self.assertEqual(child.runtime_context(raw)["observed_results"], [])
        self.assertEqual(child.ledger.spent_units, 1)
        child.reserve("new", "a", "predict_second_model")
        child.ledger.complete("new", executed=True, success=True)
        raw["observed_results"].append({"request_id": "new", "action_id": "predict_second_model",
                                          "metrics": {"p_malignant": .2}})
        result = child.runtime_context(raw)
        self.assertEqual([item["request_id"] for item in result["observed_results"]], ["new"])
        self.assertEqual(child.ledger.spent_units, 2)

    def test_branch_context_uses_frozen_values_not_mutated_input_row(self):
        parent = RunBranch(example_predictions(), BudgetLedger(), {})
        raw = runtime_raw()
        raw.update({"base_prediction": 1, "p_malignant": .95})
        context = parent.runtime_context(raw)
        self.assertEqual(context["base_prediction"], 0)
        self.assertEqual(context["p_malignant"], .1)


class RuntimePolicyTests(unittest.TestCase):
    def test_context_strips_truth_and_nonobserved_cache_recursively(self):
        ledger = BudgetLedger()
        ledger.reserve("real", "a", "predict_second_model")
        ledger.complete("real", executed=True, success=True)
        raw = runtime_raw()
        raw.update({"labels": {"a": 1}, "diagnosis": "melanoma", "skinreference": 56,
                    "eval": {"fn": True}, "unobserved_cache": {"secret": 0.9}})
        raw["observed_results"] = [
            {"request_id": "real", "action_id": "predict_second_model", "observed": True,
             "diagnosis": "hidden truth", "metrics": {"p_malignant": .8, "label": 1},
             "quality_flags": ["clipped_boundary", "label=1"]},
            {"request_id": "cache", "action_id": "stability_probe", "observed": True,
             "metrics": {"p_malignant": .99}},
        ]
        context = build_runtime_context(raw, ledger)
        serialized = json.dumps(context)
        for forbidden in ("labels", "diagnosis", "skinreference", "unobserved_cache", "hidden truth", "label=1"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(len(context["observed_results"]), 1)
        self.assertEqual(context["observed_results"][0]["metrics"], {"p_malignant": .8})

    def test_hidden_tool_outcome_cannot_change_action(self):
        ledger = BudgetLedger()
        first = runtime_raw()
        second = runtime_raw()
        for raw, outcome in ((first, .01), (second, .99)):
            raw["unobserved_cache"] = {"second_model_probability": outcome}
            raw["observed_results"] = [{"request_id": "not_executed", "action_id": "predict_second_model",
                                         "observed": True, "metrics": {"p_malignant": outcome}}]
        context1 = build_runtime_context(first, ledger)
        context2 = build_runtime_context(second, ledger)
        self.assertEqual(context1, context2)
        self.assertEqual(deterministic_fallback(context1), deterministic_fallback(context2))

    def test_derived_risk_with_unobserved_dependency_is_omitted(self):
        ledger = BudgetLedger()
        raw = runtime_raw()
        raw.update({"risk_score": .99, "risk_score_dependencies": ["cached_not_executed"]})
        self.assertNotIn("risk_score", build_runtime_context(raw, ledger))
        raw["risk_score_dependencies"] = []
        self.assertEqual(build_runtime_context(raw, ledger)["risk_score"], .99)

    def test_reserved_but_not_completed_result_is_hidden(self):
        ledger = BudgetLedger()
        ledger.reserve("r", "a", "predict_second_model")
        raw = runtime_raw()
        raw["observed_results"] = [{"request_id": "r", "action_id": "predict_second_model",
                                     "metrics": {"p_malignant": .99}}]
        self.assertEqual(build_runtime_context(raw, ledger)["observed_results"], [])

    def test_other_case_receipt_and_failed_numeric_output_are_hidden(self):
        ledger = BudgetLedger(B_visual_forwards=4)
        ledger.reserve("other", "b", "predict_second_model")
        ledger.complete("other", executed=True, success=True)
        ledger.reserve("failed", "a", "stability_probe")
        ledger.complete("failed", executed=True, success=False)
        raw = runtime_raw()
        raw["observed_results"] = [
            {"request_id": "other", "action_id": "predict_second_model", "metrics": {"p_malignant": .9}},
            {"request_id": "failed", "action_id": "stability_probe", "metrics": {"p_malignant": .9}},
        ]
        observations = build_runtime_context(raw, ledger)["observed_results"]
        self.assertEqual(observations, [{"request_id": "failed", "action_id": "stability_probe", "status": "failed"}])

    def test_invalid_llm_outputs_fail_closed_to_fallback(self):
        context = build_runtime_context(runtime_raw(), BudgetLedger())
        outputs = ["not JSON", "[]", '{"case_id":"a","action_id":"shell"}',
                   '{"case_id":"wrong","action_id":"stop"}',
                   '{"case_id":"a","action_id":"stop","labels":1}',
                   '{"case_id":"a","action_id":"stop","action_id":"retrieve_evidence"}',
                   '{"case_id":"a","action_id":NaN}']
        for payload in outputs:
            with self.subTest(payload=payload):
                decision = choose_action(payload, context)
                self.assertTrue(decision.used_fallback)
                self.assertEqual(decision.action_id, "predict_second_model")
                self.assertEqual(decision.case_id, "a")

    def test_valid_available_llm_action_passes(self):
        context = build_runtime_context(runtime_raw(), BudgetLedger())
        decision = choose_action('{"case_id":"a","action_id":"stability_probe"}', context)
        self.assertFalse(decision.used_fallback)
        self.assertEqual(decision.action_id, "stability_probe")

    def test_unknown_or_unavailable_tools_and_exhausted_budget_stop(self):
        ledger = BudgetLedger(B_visual_forwards=0, max_retrieval_calls=0)
        context = build_runtime_context(runtime_raw(), ledger)
        self.assertEqual(context["allowed_actions"], ["stop"])
        result = choose_action('{"case_id":"a","action_id":"predict_second_model"}', context)
        self.assertEqual(result.action_id, "stop")
        self.assertTrue(result.used_fallback)

    def test_tool_cap_hides_free_retrieval_from_llm_actions(self):
        ledger = BudgetLedger(max_tool_calls=1)
        ledger.reserve("r", "a", "predict_second_model")
        ledger.complete("r", executed=True, success=False)
        context = build_runtime_context(runtime_raw(), ledger)
        self.assertEqual(context["remaining_budget"], 2)
        self.assertEqual(context["remaining_tool_calls"], 0)
        self.assertEqual(context["allowed_actions"], ["stop"])
        decision = choose_action('{"case_id":"a","action_id":"retrieve_evidence"}', context)
        self.assertTrue(decision.used_fallback)
        self.assertEqual(decision.action_id, "stop")

    def test_observed_quality_flag_changes_fallback_with_available_crop(self):
        ledger = BudgetLedger(B_visual_forwards=4)
        ledger.reserve("r", "a", "predict_second_model")
        ledger.complete("r", executed=True, success=True)
        raw = runtime_raw()
        raw["observed_results"] = [{"request_id": "r", "action_id": "predict_second_model",
                                     "quality_flags": ["clipped_boundary"], "metrics": {"p_malignant": .8}}]
        context = build_runtime_context(raw, ledger)
        self.assertEqual(deterministic_fallback(context), "lesion_crop_probe")
        restricted = build_runtime_context(raw, ledger, available_actions=("stability_probe", "stop"))
        self.assertEqual(deterministic_fallback(restricted), "stability_probe")

    def test_failure_lane_has_only_stop(self):
        raw = {"case_id": "a", "p_malignant": None, "base_prediction": None,
               "prediction_status": "failed", "risk_score": .99}
        context = build_runtime_context(raw, BudgetLedger())
        self.assertEqual(context["allowed_actions"], ["stop"])
        self.assertEqual(deterministic_fallback(context), "stop")


if __name__ == "__main__":
    unittest.main()
