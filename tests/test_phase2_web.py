from fastapi.testclient import TestClient

from skinguard.api import create_app
from skinguard.runtime import SECOND,demo_cases
from skinguard.worker import tick

DENIED_FIELDS = {"truth","y","path","patient","clinical_metadata","disease","skin_tone","group","biopsed"}


def test_phase2_web_local_step_and_budget(tmp_path,monkeypatch):
    from skinguard import phase2_web
    monkeypatch.setattr(phase2_web,"real_cases",lambda *_:[dict(c,logit=0.0) for c in demo_cases()])
    monkeypatch.setattr(phase2_web,"capabilities",lambda *_:(SECOND,))
    monkeypatch.setattr(phase2_web,"execute",lambda *_:{"status":"ok","logit":.2,"score":.7,"physical_forwards":1})
    # Synthetic cases use the same state shape; train-time-only fields are absent.
    client = TestClient(create_app(tmp_path))
    def post(path,data,key):
        response = client.post(path,json=data,headers={"Idempotency-Key":key})
        assert response.status_code == 200,response.text
        return response.json()["data"]

    run = post("/api/runs",{"phase":2,"mode":"real","dataset":"pad","policy":"C2",
                            "ratio":.2,"multiplier":.25},"new")
    path = "/api/runs/" + run["id"]
    assert run["phase"]==2 and run["budget"]==3 and run["spent"]==0
    info = client.get(path + "/candidates").json()["data"]
    assert info["negative"]==12 and info["remaining"]==3
    queued = post(path+"/start",{"expected_revision":run["revision"]},"start")
    paused = post(path+"/pause",{"expected_revision":queued["revision"]},"pause")
    post(path+"/step",{"expected_revision":paused["revision"]},"step")
    assert tick(tmp_path)
    state = client.get(path).json()["data"]
    assert state["status"]=="paused" and state["spent"]==1
    for rows in client.get(path+"/review-queue").json()["data"].values():
        assert not any(DENIED_FIELDS & set(row) for row in rows)


def test_phase2_needs_explicit_live_permission(tmp_path,monkeypatch):
    monkeypatch.setenv("SKINGUARD_PHASE2_LOCK",str(tmp_path/"disabled.json"))
    client = TestClient(create_app(tmp_path))
    result = client.post("/api/runs",json={"phase":2,"mode":"real","policy":"LLM","dataset":"pad"},
                         headers={"Idempotency-Key":"blocked"})
    assert result.status_code==409
    assert result.json()["error_code"]=="LIVE_LLM_DISABLED"


def test_ddi_export_contains_only_aggregate_counts(tmp_path):
    from skinguard.runtime import make_run
    from skinguard.store import Store
    store=Store(tmp_path)
    rows=demo_cases()
    rows[0]["id"]="must-not-export-case-001"
    record=make_run("real",rows,.2,.5,"C2",dataset="ddi")
    with store.connect(write=True) as db:
        store.put(db,"run",record)
    client=TestClient(create_app(tmp_path))
    path="/api/runs/"+record["id"]+"/export"
    response=client.get(path)
    assert response.status_code==200
    assert "must-not-export-case-001" not in response.text
    assert sum(response.json()["queue_counts"].values())==len(rows)
    import io,zipfile
    with zipfile.ZipFile(io.BytesIO(client.get(path+"?format=zip").content)) as bundle:
        assert sorted(bundle.namelist())==["aggregate.json","queue_counts.csv","report.md"]
        assert all(b"must-not-export-case-001" not in bundle.read(name) for name in bundle.namelist())
