import pytest
from fastapi.testclient import TestClient

from skinguard.api import create_app
from skinguard.worker import tick


def test_durable_demo_workflow(tmp_path):
    client = TestClient(create_app(tmp_path))
    def post(url, data=None, key=None):
        response = client.post(url, json=data or {}, headers={"Idempotency-Key": key or url})
        assert response.status_code == 200, response.text
        return response.json()["data"]
    run = post("/api/runs", {"mode": "demo", "ratio": 0.2, "multiplier": 1})
    assert post("/api/runs", {"mode": "demo", "ratio": 0.2, "multiplier": 1}) == run
    url = "/api/runs/" + run["id"]
    post(url + "/start", {"expected_revision": run["revision"]})
    assert tick(tmp_path)
    state = client.get(url).json()["data"]
    post(url + "/pause", {"expected_revision": state["revision"]})
    state = client.get(url).json()["data"]
    previous_cost = state["spent"]
    post(url + "/step", {"expected_revision": state["revision"]})
    assert tick(tmp_path)
    state = client.get(url).json()["data"]
    assert state["status"] == "paused"
    assert state["spent"] == previous_cost + 1
    fork = post(url + "/branch", {"expected_revision": state["revision"], "reason": "inspect"})
    assert fork["parent_id"] == run["id"]
    assert fork["spent"] == state["spent"]
    assert client.get(url).json()["data"]["status"] == "paused"
    queue = client.get(url + "/review-queue").json()["data"]
    assert len(queue["reviews"]) == state["k"]
    assert len(queue["positive"]) and len(queue["unscored"])
    assert "truth" not in client.get(url + "/cases/" + queue["reviews"][0]["id"]).text
    assert TestClient(create_app(tmp_path)).get(url).json()["data"]["spent"] == state["spent"]


def test_pad_split_has_no_leakage(tmp_path):
    from skinguard.data import assign_splits
    rows = [{"id": str(i), "patient": str(i // 2), "sha": str(i // 3), "y": i % 2} for i in range(60)]
    a = assign_splits(rows)
    assert len(set(a.values())) == 5
    assert all(a[str(i)] == a[str(i ^ 1)] for i in range(60))
    assert all(a[str(i)] == a[str((i // 3) * 3)] for i in range(60))
    assert a == assign_splits(list(reversed(rows)))


def test_arc_routes_reject_real_without_models(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post("/api/runs", json={"mode": "real"}, headers={"Idempotency-Key": "create"})
    assert response.status_code == 409
    assert response.json()["error_code"] == "UNTRAINED_HEAD"


def test_worker_recovery_charges_interrupted_execution_once(tmp_path):
    from skinguard.runtime import demo_cases, make_run, reserve
    from skinguard.store import Store
    store = Store(tmp_path)
    run = make_run("demo", demo_cases(), .2, 1, "B3")
    run["status"] = "stepping"
    first = reserve(run)
    with store.connect(write=True) as db:
        store.put(db, "run", run)
    tick(tmp_path)
    with store.connect() as db:
        after = store.get(db, "run", run["id"])
    assert after["spent"] == first["cost"]
    assert after["status"] == "paused"
    assert after["execution"] is None
    case = next(c for c in after["cases"] if c["id"] == first["case_id"])
    result = case["observations"][first["action"]]
    assert result["id"] == first["id"]
    assert result["error_code"] == "INTERRUPTED_EXECUTION"


def test_manual_override_is_reserved_for_selected_case(tmp_path):
    from skinguard.manual import configure_override
    from skinguard.runtime import SECOND, demo_cases, make_run
    from skinguard.store import Store
    store = Store(tmp_path)
    run = make_run("demo",demo_cases(),.2,1,"B3")
    run["status"] = "stepping"
    target = run["negative"][0]
    run["cursor"] = len(run["negative"])*2
    configure_override(run,target,SECOND,[SECOND])
    with store.connect(write=True) as db:
        store.put(db,"run",run)
    assert tick(tmp_path)
    with store.connect() as db:
        result = store.get(db,"run",run["id"])
    selected = next(case for case in result["cases"] if case["id"] == target)
    assert selected["observations"][SECOND]["case_id"] == target
    assert result["spent"] == 1


def test_artifact_generation_changes_when_replaced(tmp_path):
    from skinguard.store import Problem
    from skinguard.versions import generation, require_generation
    run = {"mode":"real","generation":generation(tmp_path)}
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "base.joblib").write_bytes(b"new artifact")
    with pytest.raises(Problem, match="已更新"):
        require_generation(tmp_path,run)


def test_sealed_recipe_checks_lock_and_recipe(tmp_path):
    from skinguard.experiment import recipe_record
    from skinguard.store import Problem
    path = tmp_path / "trace.json"
    recipe = ["B1",.2,1.,None]
    result = recipe_record(path,"lock",recipe,lambda:{"sealed":True,"value":1,"seal_hash":"initial"})
    assert result["recipe"] == recipe
    with pytest.raises(Problem,match="锁定配方"):
        recipe_record(path,"other lock",recipe,lambda:None)
    with pytest.raises(Problem,match="锁定配方"):
        recipe_record(path,"lock",["B2",.2,1.,None],lambda:None)
