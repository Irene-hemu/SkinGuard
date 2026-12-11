from skinguard.phase3_medical import assign_observations, invalidate
from skinguard.runtime import SECOND


def test_medical_evidence_does_not_feed_risk_and_dependency_is_invalidated():
    case = {"id": "a", "base": 0, "p": .1, "risk": .1, "observations": {}, "excluded": [], "stale": []}
    run = {"cases": [case], "policy": "Boundary", "k": 1}
    result = {"mode": "real_local", "concept_id": "scale", "observations": [
        {"tool_id": "run_monet", "status": "ok", "score": 50},
        {"tool_id": "retrieve_medical_evidence", "status": "ok", "depends_on": ["run_monet"],
         "retrieval_attempted": True, "score": 50},
        {"tool_id": SECOND, "status": "ok", "score": .32},
    ]}
    assign_observations(run, case, result, "job")
    assert case["risk"] == .32
    invalidate(case, "run_monet")
    assert case["excluded"] == ["retrieve_medical_evidence"]
    assert case["stale"][0]["status"] == "stale"
    assert SECOND not in case["excluded"]

def test_demo_phase3_candidates_and_manual_branch(tmp_path):
    from uuid import uuid4
    from fastapi.testclient import TestClient
    from skinguard.api import create_app
    from skinguard.worker import tick

    with TestClient(create_app(tmp_path)) as browser:
        def post(path, payload):
            response = browser.post(path, json=payload, headers={"Idempotency-Key": str(uuid4())})
            assert response.status_code == 200, response.json()
            return response.json()["data"]

        run = post("/api/runs", {"phase": 3, "mode": "demo", "policy": "Boundary"})
        path = "/api/runs/" + run["id"]
        candidates = browser.get(path + "/candidates").json()["data"]
        assert candidates["phase"] == 3 and candidates["candidates"]
        run = post(path + "/start", {"expected_revision": run["revision"]})
        run = post(path + "/pause", {"expected_revision": run["revision"]})
        case_id = candidates["candidates"][0]["case_id"]
        child = post(path + "/medical-inspection", {"expected_revision": run["revision"],
            "case_id": case_id, "concept_id": "scale"})
        assert child["parent_id"] == run["id"] and child["spent"] == 2
        assert tick(tmp_path)
        observed = browser.get("/api/runs/" + child["id"] + "/cases/" + case_id).json()["data"]
        assert observed["medical_inspection"]["local_only"]
        assert observed["observations"]["run_monet"]["status"] == "synthetic"
        parent = browser.get(path + "/cases/" + case_id).json()["data"]
        assert "run_monet" not in parent["observations"]
