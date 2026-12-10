"""Loopback-only HTTP entry points."""
import csv
import io
import json
import os
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .manual import configure_override
from .versions import generation, require_generation
from .runtime import COST, demo_cases, make_run, queues, summary, transition
from .store import Problem, Store, uid

WEB = Path(__file__).with_name("web")


def ok(data):
    return {"ok": True, "data": data, "error_code": None, "message": "", "retryable": False,
            "required_fields": []}


class ConfigInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ratio: float = Field(.2, ge=0, le=1)
    multiplier: float = Field(1., ge=0, le=2)


class RunInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: str = "demo"
    ratio: float = Field(0.2, ge=0, le=1)
    multiplier: float = Field(1, ge=0, le=2)
    policy: str = "B3"
    split: str = "policy_validation"


def create_app(root=None):
    app = FastAPI(title="SkinGuard", docs_url=None, redoc_url=None)
    store = Store(root or Path(os.environ.get("SKINGUARD_STATE", ".runtime")))
    app.state.store = store
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.middleware("http")
    async def same_origin(request, call_next):
        host = request.headers.get("host", "").split(":")[0]
        origin = request.headers.get("origin")
        if host not in {"localhost", "127.0.0.1", "testserver"} or (
            origin and origin != f"{request.url.scheme}://{request.headers.get('host')}"
        ):
            return JSONResponse(dict(ok(None), ok=False, error_code="ORIGIN_REJECTED"), 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(Problem)
    def error(_, exc):
        return JSONResponse(dict(ok(None), ok=False, error_code=exc.code, message=exc.detail), exc.status)

    @app.exception_handler(RequestValidationError)
    def validation(_, exc):
        fields = [".".join(str(part) for part in e["loc"]) for e in exc.errors()]
        return JSONResponse(dict(ok(None), ok=False, error_code="INVALID_REQUEST",
                                 message="请求参数无效", required_fields=fields), 422)

    def mutate(request, payload, callback):
        return ok(store.mutate(request.url.path, request.headers.get("Idempotency-Key"), payload, callback))

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/api/experiment")
    def experiment_results():
        base = Path(__file__).resolve().parents[2]
        path = base / "results" / "primary_results.json"
        if not path.is_file():
            return ok({"status":"pending"})
        return ok(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/api/experiment/figure/{figure}")
    def experiment_figure(figure: str):
        if figure not in {"primary_capture","budget_capture"}:
            raise Problem("NOT_FOUND", "该图不存在", 404)
        path = Path(__file__).resolve().parents[2] / "figures" / (figure + ".png")
        if not path.is_file():
            raise Problem("NOT_FOUND", "该图尚未生成", 404)
        return FileResponse(path)

    @app.get("/api/health")
    def health():
        from .worker import online
        return ok({"database": "ready", "worker": online(store), "cloud": "optional_disabled"})

    @app.get("/api/config")
    def config():
        preferences = {"ratio": .2, "multiplier": 1.}
        with store.connect() as db:
            try:
                preferences.update(store.get(db, "meta", "preferences"))
            except Problem:
                pass
        from .policy import local_profiles
        profiles = local_profiles(Path("../api/api"))
        return ok({"dataset": "PAD-UFES-20", "auth": "loopback", "cloud": "optional_disabled",
                   "ddi": "optional_disabled", "data_root": str(Path("../Data").resolve()),
                   "provider_profiles":len(profiles),
                   "secret_configured":(store.root / "local_secret").is_file() or any(p.get("key") for p in profiles),
                   "preferences": {k:preferences[k] for k in ("ratio", "multiplier")}})

    @app.put("/api/config")
    def save_config(request: Request, body: ConfigInput):
        def save(db):
            store.put(db,"meta",{"id":"preferences",**body.model_dump()})
            return body.model_dump()
        return mutate(request,body.model_dump(),save)

    @app.post("/api/secrets")
    def save_secret(request: Request, body: dict):
        key = body.get("api_key")
        if set(body) != {"api_key"} or not isinstance(key,str) or not (8 <= len(key) <= 512):
            raise Problem("INVALID_SECRET", "密钥格式无效", 400)
        def save(_db):
            with NamedTemporaryFile(mode="w",encoding="utf-8",dir=store.root,delete=False) as file:
                file.write(key)
            Path(file.name).replace(store.root / "local_secret")
            return {"configured":True}
        # Deduplicate using a hash of the body rather than retaining the secret in SQLite.
        from hashlib import sha256
        return mutate(request,{"digest":sha256(key.encode()).hexdigest()},save)

    @app.post("/api/config/check")
    def config_check(request: Request):
        def check(_db):
            from .vision import model_status
            return {"pad": (Path("../Data/PAD-UFES-20/metadata.csv").is_file()),
                    "models": model_status(store.root), "cloud": "optional_disabled"}
        return mutate(request, {}, check)

    @app.get("/api/runs")
    def read_runs():
        with store.connect() as db:
            return ok([summary(run) for run in store.list(db, "run")])

    @app.post("/api/runs")
    def new_run(request: Request, body: RunInput):
        def create(db):
            if body.mode not in {"demo", "real"} or body.policy not in {"B0", "B1", "B2", "B3", "B4", "B5", "A"}:
                raise Problem("INVALID_REQUEST", "模式或策略未注册", 400)
            if body.mode == "real":
                if body.policy == "A":
                    raise Problem("LIVE_LLM_DISABLED", "真实校内 API 当前关闭，可使用本地策略")
                from .vision import real_cases, update_risk
                cases = real_cases(store.root, body.split)
                if body.policy not in {"B0", "B1"}:
                    for case in cases:
                        if case["base"] == 0:
                            update_risk(store.root, case, empty=True)
            else:
                cases = demo_cases()
            run = make_run(body.mode, cases, body.ratio, body.multiplier, body.policy, split=body.split)
            if body.mode == "real":
                run["generation"] = generation(store.root)
            store.put(db, "run", run)
            store.event(db, run["id"], "created", mode=run["mode"])
            return summary(run)
        return mutate(request, body.model_dump(), create)

    def load(id_):
        with store.connect() as db:
            return store.get(db, "run", id_)

    @app.get("/api/runs/{id_}")
    def get_run(id_: str):
        return ok(summary(load(id_)))

    @app.get("/api/runs/{id_}/review-queue")
    def review_queue(id_: str):
        return ok(queues(load(id_)))

    @app.get("/api/runs/{id_}/events")
    def events(id_: str, after: int = 0):
        load(id_)
        return ok(store.events(id_, after))

    @app.get("/api/runs/{id_}/cases/{case_id}")
    def case_details(id_: str, case_id: str):
        case = next((case for case in load(id_)["cases"] if case["id"] == case_id), None)
        if not case:
            raise Problem("NOT_FOUND", "找不到病例", 404)
        return ok(case)

    @app.get("/api/runs/{id_}/cases/{case_id}/image/{view}")
    def image(id_: str, case_id: str, view: str):
        run = load(id_)
        if run["mode"] != "real" or not any(c["id"] == case_id for c in run["cases"]):
            raise Problem("NOT_FOUND", "该病例没有真实图像", 404)
        from .vision import image_path
        return FileResponse(image_path(store.root, case_id, view))

    @app.post("/api/runs/{id_}/cases/{case_id}/evidence")
    def report_evidence(id_: str, case_id: str, request: Request, body: dict):
        from .retrieval import retrieve
        themes = {
            "quality":"图像质量 曝光 焦点 覆盖范围",
            "stability":"模型旋转稳定性 扰动敏感性",
            "fairness":"公平性 组间差异 复核负担 肤色",
        }
        def fetch(db):
            run = store.get(db, "run", id_)
            case = next((c for c in run["cases"] if c["id"] == case_id), None)
            theme = body.get("theme")
            if case is None or theme not in themes:
                raise Problem("INVALID_REQUEST", "病例或报告主题无效", 400)
            record_id = id_ + ":" + case_id
            try:
                return store.get(db, "evidence", record_id)["record"]
            except Problem:
                pass
            record = retrieve(store.root, themes[theme])
            store.put(db,"evidence",{"id":record_id,"record":record})
            store.event(db,id_,"retrieval",case_id=case_id,status=record["status"],
                        query_attempts=record["query_attempts"])
            return record
        return mutate(request,body,fetch)

    @app.get("/api/runs/{id_}/export")
    def export(id_: str, format: str = "json"):
        run = load(id_)
        output = {"schema_version": 1, "run": summary(run), "queues": queues(run)}
        media = "application/json"
        payload = json.dumps(output, ensure_ascii=False, indent=2)
        if format in {"csv", "zip", "md"}:
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(["mode", "case_id", "queue", "base_score", "risk_score"])
            for group, entries in output["queues"].items():
                for case in entries:
                    writer.writerow([run["mode"], case["id"], group, case["p"], case["risk"]])
            metrics = output["queues"]
            report = (f'# SkinGuard {run["mode"].upper()} 批次\n\n'
                      f'- 批次 {id_}\n- 策略 {run["policy"]}\n- 状态 {run["status"]}\n'
                      f'- 额外推理 {run["spent"]}/{run["budget"]}\n'
                      f'- 额外复核 {len(metrics["reviews"])}\n'
                      f'- 本轮未入选 {len(metrics["remaining"])}\n'
                      f'- 基础疑恶 {len(metrics["positive"])}\n'
                      f'- 无法自动评估 {len(metrics["unscored"])}\n')
            if format == "csv":
                media, payload = "text/csv", buffer.getvalue()
            elif format == "md":
                media, payload = "text/markdown", report
            else:
                output_bytes = io.BytesIO()
                with zipfile.ZipFile(output_bytes,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
                    bundle.writestr("run.json",payload)
                    bundle.writestr("queues.csv",buffer.getvalue())
                    bundle.writestr("report.md",report)
                    with store.connect() as db:
                        for job in store.list(db,"job"):
                            if job.get("options",{}).get("run_id") == id_ and "result" in job:
                                bundle.writestr("evaluation.json",json.dumps(job["result"],ensure_ascii=False,indent=2))
                                break
                media, payload = "application/zip", output_bytes.getvalue()
        elif format != "json":
            raise Problem("INVALID_FORMAT", "导出支持 JSON、CSV、Markdown 和 ZIP", 400)
        return Response(payload, media_type=media, headers={
            "Content-Disposition": f'attachment; filename="skinguard-{id_}.{format}"'})

    @app.post("/api/runs/{id_}/{operation}")
    def change_run(id_: str, operation: str, request: Request, body: dict):
        def change(db):
            run = store.get(db, "run", id_)
            if operation in {"start","step","resume","branch","seal","evaluate"}:
                require_generation(store.root,run)
            if operation == "evaluate":
                if not run["sealed"] or run["human_modified"]:
                    raise Problem("EVALUATION_NOT_ALLOWED", "需要封存的自动运行")
                return enqueue(db, "evaluate", {"run_id": id_})
            result = transition(run, operation, body)
            store.put(db, "run", run)
            if result is not run:
                action = body.get("next_action")
                if action:
                    allowed = list(COST)
                    if run["mode"] == "real":
                        from .vision import runtime_capabilities
                        allowed = runtime_capabilities(store.root)
                    configure_override(result,body.get("case_id"),action,allowed)
                store.put(db, "run", result)
                store.event(db, result["id"], "branched_from", run_id=id_)
            store.event(db, id_, operation, revision=run["revision"], status=run["status"])
            return summary(result)
        return mutate(request, body, change)

    def enqueue(db, task, options):
        if task not in {"audit", "split", "embed", "train", "calibrate", "riskfit",
                        "build_corpus", "evaluate", "predict"}:
            raise Problem("UNKNOWN_JOB", "未知准备任务", 400)
        job = {"id": uid(), "task": task, "status": "queued", "options": options}
        store.put(db, "job", job)
        return job

    @app.post("/api/jobs")
    def new_job(request: Request, body: dict):
        options = body.get("options", {})
        if options or body.get("task") == "evaluate":
            raise Problem("INVALID_REQUEST", "请通过已注册的数据和运行入口启动任务", 400)
        return mutate(request, body, lambda db: enqueue(db, body.get("task"), options))

    @app.post("/api/datasets/import")
    def import_dataset(request: Request):
        return mutate(request, {}, lambda db: enqueue(db, "audit", {}))

    @app.get("/api/jobs")
    def jobs():
        with store.connect() as db:
            return ok(store.list(db, "job"))

    @app.get("/api/jobs/{id_}")
    def job(id_: str):
        with store.connect() as db:
            return ok(store.get(db, "job", id_))

    return app


def factory():
    return create_app()
