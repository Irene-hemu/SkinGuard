"""Loopback-only HTTP entry points."""
import csv
import io
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .data import data_root
from .manual import configure_override
from .phase2_web import settings
from .versions import generation
from .runtime import COST, demo_cases, make_run, queues, summary, transition
from .store import Problem, Store, uid

PROJECT = Path(__file__).resolve().parents[2]
WEB = PROJECT / "web"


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
    phase: int = 1
    dataset: str = "pad"


HUMAN_REVIEW_DECISIONS = {"pending", "refer_biopsy", "observe", "recheck"}


class HumanReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ddi_id: int
    decision: str
    note: str = Field("", max_length=1000)


def _read_csv_rows(path: Path):
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_json_obj(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _build_phase10_cases(p10: Path, store_root: Path):
    ddi_summary = _read_csv_rows(p10 / "ddi_benchmark_summary.csv")
    top_k_samples = _read_json_obj(p10 / "top_k_audit_samples.json", [])
    pred_rows = _read_csv_rows(p10 / "ddi_test_predictions.csv")
    hr_path = store_root / "phase10_human_review.json"
    hr_store = _read_json_obj(hr_path, {})

    thresh_spec80 = 0.0
    for row in ddi_summary:
        if row.get("arm") == "Fusion_Num_VLM_FairCal":
            thresh_spec80 = float(row["thresh_spec80"])
            break

    top_k_map = {int(item["ddi_id"]): item for item in top_k_samples}
    cases = []
    for row in pred_rows:
        ddi_id = int(row["DDI_ID"])
        top_item = top_k_map.get(ddi_id)
        brief = top_item.get("brief") if top_item else None
        conflict_flag = bool(brief and brief.get("conflict_flag"))
        selective_triggered = row["selective_triggered"] == "True"
        est_skin_tone = str(row["est_skin_tone"])
        score_faircal = float(row["score_Fusion_Num_VLM_FairCal"])
        in_top_k = top_item is not None
        high_risk_spec80 = score_faircal >= thresh_spec80

        reasons = []
        if in_top_k:
            reasons.append("Top-18 高危入列")
        if conflict_flag:
            reasons.append("跨模块分歧 (conflict_flag)")
        if high_risk_spec80:
            reasons.append("高危阈值命中 (Spec≥80%)")
        if selective_triggered or est_skin_tone == "56":
            reasons.append("深肤色/不确定边界路由")

        saved_hr = hr_store.get(str(ddi_id), {"decision": "pending", "note": "", "updated_at": ""})
        cases.append({
            "ddi_id": ddi_id,
            "ddi_file": row["DDI_file"],
            "true_malignant": row["malignant"] == "True",
            "true_skin_tone": str(row["skin_tone"]),
            "disease": row["disease"],
            "auto_ita": str(row["auto_ita"]),
            "prob_resnet_raw": round(float(row["prob_ResNet50_Raw_P0"]), 4),
            "prob_vit_raw": round(float(row["prob_ViT_Raw_P0"]), 4),
            "prob_resnet_tta": round(float(row["prob_ResNet50_TTA_Bal"]), 4),
            "prob_vit_tta": round(float(row["prob_ViT_TTA_Bal"]), 4),
            "score_numeric_stack": round(float(row["score_Numeric_Stack"]), 4),
            "prob_numeric_stack": round(float(row["prob_Numeric_Stack"]), 4),
            "est_skin_tone": est_skin_tone,
            "p_dark": round(float(row["p_dark"]), 4),
            "alpha_vlm": round(float(row["alpha_vlm"]), 4),
            "selective_triggered": selective_triggered,
            "score_vlm_zeroshot": round(float(row["score_VLM_ZeroShot_Crop"]), 4),
            "prob_vlm_zeroshot": round(float(row["prob_VLM_ZeroShot_Crop"]), 4),
            "score_vlm_caserag": round(float(row["score_VLM_CaseRAG"]), 4),
            "prob_vlm_caserag": round(float(row["prob_VLM_CaseRAG"]), 4),
            "prob_fusion_num_vlm": round(float(row["prob_Fusion_Num_VLM"]), 4),
            "score_fusion_num_vlm_faircal": round(score_faircal, 4),
            "prob_fusion_num_vlm_faircal": round(float(row["prob_Fusion_Num_VLM_FairCal"]), 4),
            "prob_softgate_pdark": round(float(row["prob_Fusion_SoftGate_pDark"]), 4),
            "top_k_rank": top_item["rank"] if top_item else None,
            "similar_cases": top_item["similar_cases"] if top_item else [],
            "brief": brief,
            "conflict_flag": conflict_flag,
            "in_top_k": in_top_k,
            "high_risk_spec80": high_risk_spec80,
            "human_review_reasons": reasons,
            "human_review_required": len(reasons) > 0,
            "human_review": {
                "decision": saved_hr.get("decision", "pending"),
                "note": saved_hr.get("note", ""),
                "updated_at": saved_hr.get("updated_at", ""),
            },
        })

    cases.sort(key=lambda c: (-c["prob_fusion_num_vlm_faircal"], c["ddi_id"]))
    counts = {
        "total_cases": len(cases),
        "required_total": sum(1 for c in cases if c["human_review_required"]),
        "high_risk_spec80": sum(1 for c in cases if c["high_risk_spec80"]),
        "top_k_count": sum(1 for c in cases if c["in_top_k"]),
        "conflict_count": sum(1 for c in cases if c["conflict_flag"]),
        "reviewed_count": sum(1 for c in cases if c["human_review_required"] and c["human_review"]["decision"] != "pending"),
        "pending_count": sum(1 for c in cases if c["human_review_required"] and c["human_review"]["decision"] == "pending"),
    }
    return ddi_summary, top_k_samples, cases, counts


def create_app(root=None):
    app = FastAPI(title="SkinGuard", docs_url=None, redoc_url=None)
    store = Store(root or Path(os.environ.get("SKINGUARD_STATE", ".runtime")))
    app.state.store = store
    app.mount("/static", StaticFiles(directory=WEB), name="static")
    phase10_dir = PROJECT / "phase10"
    if phase10_dir.is_dir():
        app.mount("/phase10_assets", StaticFiles(directory=phase10_dir), name="phase10_assets")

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

    @app.get("/api/phase7_full_evidence_review/{fold}/{rank}")
    def phase7_review(fold: int, rank: int):
        from .phase7_full_evidence_review import replay
        return ok(replay(store.root, fold, rank))

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/api/phase10")
    def phase10_overview():
        p10 = PROJECT / "phase10"
        cv5_summary = _read_csv_rows(p10 / "cv5_651_summary.csv")
        cv5_breakdown = _read_csv_rows(p10 / "cv5_651_skin_tone_breakdown.csv")
        cv5_diag = _read_json_obj(p10 / "cv5_651_diagnostics.json", {})
        ddi_summary, top_k_samples, cases, hr_counts = _build_phase10_cases(p10, store.root)

        # Compute exact Acc@Spec80 (overall and per-skin-tone) from cv5_651_predictions.csv
        acc_by_arm = {}
        pred_rows = _read_csv_rows(p10 / "cv5_651_predictions.csv")
        if pred_rows and cv5_summary:
            y_all = [1 if r["malignant"] == "True" else 0 for r in pred_rows]
            tones = [str(r["skin_tone"]) for r in pred_rows]
            for srow in cv5_summary:
                arm = srow["arm"]
                col = f"score_{arm}"
                if col not in pred_rows[0]:
                    continue
                vals = [float(r[col]) for r in pred_rows]
                cands = sorted(set(vals), reverse=True)
                best_key, best_thr = None, cands[0]
                for thr in cands:
                    tn = fp = tp = fn = 0
                    for yt, sc in zip(y_all, vals):
                        pr = 1 if sc >= thr else 0
                        if yt == 0 and pr == 0:
                            tn += 1
                        elif yt == 0 and pr == 1:
                            fp += 1
                        elif yt == 1 and pr == 1:
                            tp += 1
                        else:
                            fn += 1
                    spec = tn / (tn + fp) if (tn + fp) else 0.0
                    sens = tp / (tp + fn) if (tp + fn) else 0.0
                    if spec >= 0.80:
                        key = (sens, spec, thr)
                        if best_key is None or key > best_key:
                            best_key, best_thr = key, thr
                preds = [1 if v >= best_thr else 0 for v in vals]
                acc_all = sum(1 for yt, yp in zip(y_all, preds) if yt == yp) / len(y_all)
                tone_acc = {}
                for g in ("12", "34", "56"):
                    idx = [i for i, t in enumerate(tones) if t == g]
                    tone_acc[g] = round(sum(1 for i in idx if y_all[i] == preds[i]) / len(idx), 4) if idx else 0.0
                acc_by_arm[arm] = {"overall": round(acc_all, 4), "by_tone": tone_acc}

        fig_names = [
            "fig1_roc_pr_bootstrap.png",
            "fig2_fairness_dumbbell_calibration.png",
            "fig3_mechanism_ablation.png",
            "softgate_curve.png",
            "cv5_651_comparison.png",
            "ddi_comparison.png",
        ]
        figures = [f"/phase10_assets/{name}" for name in fig_names if (p10 / name).is_file()]
        return ok({
            "cv5_summary": cv5_summary,
            "cv5_skin_tone_breakdown": cv5_breakdown,
            "cv5_accuracy": acc_by_arm,
            "cv5_diagnostics": cv5_diag,
            "ddi_benchmark_summary": ddi_summary,
            "top_k_audit_samples": top_k_samples,
            "cases": cases,
            "human_review_counts": hr_counts,
            "figures": figures,
        })

    @app.post("/api/phase10/human_review")
    def save_phase10_human_review(body: HumanReviewInput):
        if body.decision not in HUMAN_REVIEW_DECISIONS:
            raise Problem("INVALID_REQUEST", "无效复核结论", 422)
        store.root.mkdir(parents=True, exist_ok=True)
        hr_path = store.root / "phase10_human_review.json"
        hr_store = _read_json_obj(hr_path, {})
        entry = {
            "ddi_id": int(body.ddi_id),
            "decision": body.decision,
            "note": body.note.strip(),
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        hr_store[str(body.ddi_id)] = entry
        hr_path.write_text(json.dumps(hr_store, ensure_ascii=False, indent=2), encoding="utf-8")
        return ok(entry)

    @app.get("/api/phase10/human_review/export")
    def export_phase10_human_review():
        _, _, cases, _ = _build_phase10_cases(PROJECT / "phase10", store.root)
        queue = [c for c in cases if c["human_review_required"]]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "DDI_ID", "DDI_file", "disease", "est_skin_tone", "p_dark",
            "prob_ResNet50_Raw", "prob_ViT_Raw", "prob_Numeric_Stack",
            "score_VLM_ZeroShot", "score_VLM_CaseRAG", "prob_Fusion_Num_VLM_FairCal",
            "prob_SoftGate_pDark", "alpha_vlm", "selective_triggered", "conflict_flag",
            "human_review_reasons", "decision", "note", "updated_at",
        ])
        for c in queue:
            hr = c["human_review"]
            writer.writerow([
                c["ddi_id"], c["ddi_file"], c["disease"], c["est_skin_tone"], c["p_dark"],
                c["prob_resnet_raw"], c["prob_vit_raw"], c["prob_numeric_stack"],
                c["score_vlm_zeroshot"], c["score_vlm_caserag"], c["prob_fusion_num_vlm_faircal"],
                c["prob_softgate_pdark"], c["alpha_vlm"], c["selective_triggered"], c["conflict_flag"],
                "; ".join(c["human_review_reasons"]), hr["decision"], hr["note"], hr["updated_at"],
            ])
        return Response(
            content=buf.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="skinguard_human_review_queue.csv"'},
        )

    @app.get("/api/experiment")
    def experiment_results():
        path = PROJECT / "results" / "primary_results.json"
        if not path.is_file():
            return ok({"status":"pending"})
        return ok(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/api/phase2")
    def phase2_settings():
        return ok(settings(store.root)[1])

    @app.get("/api/phase2/results")
    def phase2_results():
        base = PROJECT / "phase2"
        paths = {"pad":base/"results/primary_results.json","ddi":base/"ddi/summary.json",
                 "llm":base/"results/llm_h2.json"}
        return ok({name:json.loads(path.read_text(encoding="utf-8")) for name,path in paths.items()
                   if path.is_file()})

    @app.get("/api/phase3")
    def phase3_status():
        from .phase3_medical import tool_status, CONCEPT_INTENTS
        from .phase2_provider import CANONICAL_LEDGER_ROOT, CAMPAIGN_CAP
        from contextlib import closing
        import sqlite3
        path = CANONICAL_LEDGER_ROOT / "phase2_llm.sqlite"
        ledger = {"available": path.is_file(), "cap": CAMPAIGN_CAP}
        if path.is_file():
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                ledger["used"] = db.execute("SELECT COUNT(*) FROM phase2_calls").fetchone()[0]
                ledger["remaining"] = max(0, CAMPAIGN_CAP - ledger["used"])
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='phase3_transport_state'").fetchone():
                    cooldown, active, failures, block = db.execute(
                        "SELECT next_allowed,active_until,failure_streak,hard_block FROM phase3_transport_state"
                    ).fetchone()
                    ledger.update(next_allowed_at=cooldown, active_until=active,
                                  failure_streak=failures, hard_block=block)
        return ok(tool_status(store.root) | {"registered_concepts": list(CONCEPT_INTENTS), "ledger": ledger})

    @app.get("/api/phase4")
    def phase4_status():
        from .phase4_medical import readiness
        return ok(readiness(store.root))

    @app.get("/api/phase4/results")
    def phase4_results():
        path = PROJECT / "phase4/results/main_comparison.csv"
        if not path.is_file():
            return ok({"scope": "pending", "results": []})
        with path.open(newline="", encoding="utf-8") as handle:
            results = list(csv.DictReader(handle))
        transfer = path.with_name("diverse_transfer.json")
        if transfer.is_file():
            arms = json.loads(transfer.read_text())["arms"]
            for name in ("pool6", "pool12"):
                row = arms[name]
                costs = row["costs"]
                results.append({"policy": name, "captured_fn": row["captured_fn"],
                                "initial_fn": row["initial_fn"],
                                "logical_forwards": costs["predict_second_model"] + costs["run_monet"]})
        streams = []
        for arm in ("e1", "diverse"):
            receipt = path.parents[1] / "llm" / f"{arm}_live.json"
            if not receipt.is_file():
                continue
            report = json.loads(receipt.read_text())
            attempts = report["receipts"]
            summary = {"arm": arm, "requests": len(attempts), "status": report["status"],
                       "rate_limits": sum(r["http_status"] == 429 for r in attempts),
                       "decisions": sum(r["stream_complete"] and r["code"] == "VALIDATED" for r in attempts)}
            if report["status"] == "complete":
                endpoint = report["E1"] if arm == "e1" else report["endpoint"]
                summary.update(captured_fn=endpoint["captured_fn"], initial_fn=endpoint["initial_fn"])
            streams.append(summary)
        first_window = path.parents[1] / "llm/first_window.json"
        comparison = None
        if first_window.is_file():
            audit = json.loads(first_window.read_text())
            comparison = {arm: {key: audit[arm][key] for key in
                          ("distinct_cases", "logical_checks", "remaining_tools_on_selected_cases")}
                          for arm in ("E0", "E1")}
        return ok({"scope": "nested_development", "results": results, "streams": streams,
                   "first_window": comparison})

    @app.get("/api/phase5/results")
    def phase5_results():
        directory = PROJECT / "phase5"
        results = directory / "results.json"
        if not results.is_file():
            return ok(None)
        report = json.loads(results.read_text())
        audit_path = directory / "audit.json"
        audit = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
        arms = {}
        for name, row in report["arms"].items():
            arms[name] = {k: row.get(k) for k in (
                "status", "spent", "initial_fn", "captured_fn", "distinct_cases", "matched", "selected_matches")}
            if report["binding"] == audit.get("binding") and name in audit["arms"]:
                arms[name]["rounds"] = audit["arms"][name]["windows"]
        return ok({"arms": arms, "requests": len(report["receipts"]),
                   "plans": sum(r["code"] == "VALIDATED" for r in report["receipts"])})

    def phase4_reviewer(request):
        from .phase4_review import ReviewStore
        reviews = ReviewStore(store.root)
        return reviews, reviews.identity(request.headers.get("X-SkinGuard-Review"))

    @app.get("/api/phase4/review/{kind}/template")
    def phase4_review_template(kind: str, request: Request):
        reviews, rater = phase4_reviewer(request)
        return Response(reviews.template(rater, kind), media_type="text/csv")

    @app.get("/api/phase4/review/{kind}/receipt")
    def phase4_review_receipt(kind: str, request: Request):
        reviews, rater = phase4_reviewer(request)
        return ok(reviews.receipt(rater, kind))

    @app.post("/api/phase4/review/{kind}/submission")
    def phase4_review_submission(kind: str, request: Request, body: dict):
        reviews, rater = phase4_reviewer(request)
        records = reviews.parse(rater, kind, body.get("csv"))
        return ok(reviews.write_submission(rater, kind, records))

    @app.get("/api/phase4/review/monet/image/{case_token}")
    def phase4_review_image(case_token: str, request: Request):
        from .vision import image_path
        reviews, _ = phase4_reviewer(request)
        image = image_path(store.root, reviews.image_case(case_token), "original")
        return Response(image.read_bytes(), media_type="image/jpeg")

    @app.get("/api/phase4/review/medrag/question/{question_id}")
    def phase4_review_question(question_id: str, request: Request):
        reviews, _ = phase4_reviewer(request)
        return ok(reviews.question(question_id))

    @app.get("/api/phase3/results")
    def phase3_results():
        base = PROJECT / "phase3/results"
        names = ("h2_stream", "h3_local", "h5_development")
        return ok({name: json.loads((base / f"{name}.json").read_text(encoding="utf-8"))
                   for name in names if (base / f"{name}.json").is_file()})

    @app.get("/api/experiment/figure/{figure}")
    def experiment_figure(figure: str):
        if figure not in {"primary_capture","budget_capture"}:
            raise Problem("NOT_FOUND", "该图不存在", 404)
        path = PROJECT / "figures" / (figure + ".png")
        if not path.is_file():
            raise Problem("NOT_FOUND", "该图尚未生成", 404)
        return FileResponse(path)

    @app.get("/api/health")
    def health():
        from .worker import online
        phase2 = settings(store.root)[1]
        return ok({"database":"ready","worker":online(store),
                   "cloud":"phase2_authorized" if phase2["pad_cloud_authorized"] else "optional_disabled"})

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
        phase2 = settings(store.root)[1]
        return ok({"dataset":"PAD-UFES-20","auth":"loopback",
                   "cloud":"phase2_authorized" if phase2["pad_cloud_authorized"] else "optional_disabled",
                   "ddi":"phase2_local" if phase2["ddi_ready"] else "optional_disabled","data_root": str(Path("../Data").resolve()),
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
            return {"pad": (data_root() / "PAD-UFES-20/metadata.csv").is_file(),
                     "models": model_status(store.root),
                    "phase2":settings(store.root)[1]}
        return mutate(request, {}, check)

    @app.get("/api/runs")
    def read_runs():
        with store.connect() as db:
            return ok([summary(run) for run in store.list(db, "run")])

    @app.post("/api/runs")
    def new_run(request: Request, body: RunInput):
        def create(db):
            if body.phase == 4:
                from .phase4_development import main_budget
                from .phase4_medical import POLICY, STUDY_MODE, protocol_version
                from .phase4_strong import STRONG_MODE, STRONG_POLICY, load_locked_head, predict_score
                from .vision import real_cases
                if ((body.mode, body.dataset, body.split) != ("real", "pad", "policy_validation")
                        or body.policy not in {POLICY, STRONG_POLICY}):
                    raise Problem("PHASE4_MODE_UNAVAILABLE", "仅启用真实 PAD 开发批次的本地工程流程", 400)
                if (body.ratio, body.multiplier) != (.2, .5):
                    raise Problem("PHASE4_BUDGET_LOCK", "第四阶段固定 20% 复核名额和 50% 额外视觉预算", 400)
                cases = real_cases(store.root, body.split)
                lock_hash, mode = protocol_version(), STUDY_MODE
                if body.policy == STRONG_POLICY:
                    heads, lock_hash = load_locked_head(store.root)
                    mode = STRONG_MODE
                    for case in cases:
                        case["risk"] = predict_score(heads, case)
                run = make_run("real", cases, .2, .5, body.policy, phase=4,
                               dataset="pad", split=body.split, generation=generation(store.root),
                               phase4_protocol=lock_hash, study_mode=mode)
                run["k"], run["budget"] = main_budget(len(run["negative"]))
                store.put(db, "run", run)
                store.event(db, run["id"], "created", mode="real", phase=4, dataset="pad")
                return summary(run)
            if body.phase == 2 and body.mode == "real":
                from .phase2_web import build_run
                run = build_run(store.root,body)
                store.put(db,"run",run)
                store.event(db,run["id"],"created",mode="real",phase=2,dataset=body.dataset)
                return summary(run)
            if body.phase == 3:
                from .phase2 import initial_run
                if (body.dataset != "pad" or body.mode not in {"real", "demo"}
                        or body.policy not in {"Boundary", "Fixed-first", "High-risk", "Random"}
                        or body.split != "policy_validation"):
                    raise Problem("PHASE3_POLICY_INVALID", "仅支持本地 PAD 开发和 DEMO 策略", 400)
                if body.mode == "real":
                    from .vision import real_cases
                    cases = real_cases(store.root, body.split)
                else:
                    cases = demo_cases()
                run = initial_run(store.root if body.mode == "real" else None, cases,
                                  body.policy, body.ratio, body.multiplier)
                run.update(phase=3, dataset="pad", split=body.split, mode=body.mode)
                if body.mode == "real":
                    run["generation"] = generation(store.root)
                store.put(db, "run", run)
                store.event(db, run["id"], "created", mode=run["mode"], phase=3, dataset="pad")
                return summary(run)
            if body.phase != 1 or body.dataset != "pad":
                raise Problem("INVALID_REQUEST","阶段及模式组合不支持",400)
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

    @app.get("/api/runs/{id_}/candidates")
    def candidates(id_: str):
        from .phase2_web import candidate_summary, capabilities
        run = load(id_)
        if run.get("phase") == 4:
            from .phase3_monet import available
            from .phase4_medical import options
            ranking = queues(run)
            ranks = {case["id"]: i for i, case in enumerate(ranking["reviews"] + ranking["remaining"], 1)}
            candidates = options(run, monet=available(store.root))
            return ok({"phase": 4, "negative": len(run["negative"]), "remaining": run["budget"]-run["spent"],
                       "candidates": [{"case_id": case["id"], "rank": ranks[case["id"]], "risk": case["risk"],
                                       "actions": [a.tool for a in checks]} for case, checks in candidates[:12]]})
        if run.get("phase") == 3:
            from .phase3_policy import global_candidates
            return ok({"phase": 3, "negative": len(run["negative"]),
                       "remaining": run["budget"] - run["spent"],
                       "candidates": [entry | {"actions": [entry["tool_id"]]} for entry in global_candidates(run)]})
        if run.get("phase") != 2:
            return ok({"phase":1})
        return ok(candidate_summary(run,capabilities(store.root,run)))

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
        if run.get("dataset") == "ddi":
            from .phase2_ddi import image_bytes
            data,media = image_bytes(store.root,case_id,view,
                                     authorized=settings(store.root)[1]["ddi_authorized"])
            return Response(data,media_type=media)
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

    def export_ddi(run,format):
        counts = {key:len(rows) for key,rows in queues(run).items()}
        payload = {"schema_version":1,"scope":"DDI aggregate image-level local research",
                   "run":summary(run),"queue_counts":counts}
        if run["sealed"] and not run["human_modified"]:
            with store.connect() as db:
                for job in store.list(db,"job"):
                    if job.get("options",{}).get("run_id")==run["id"] and job.get("result"):
                        payload["aggregate_evaluation"] = job["result"]
                        break
        raw = json.dumps(payload,ensure_ascii=False,indent=2)
        buf = io.StringIO()
        writer = csv.writer(buf,lineterminator="\n")
        writer.writerow(["queue","images"])
        writer.writerows(counts.items())
        report = "# DDI aggregate review\n\n"+"\n".join(f"- {k}: {v}" for k,v in counts.items())
        if format=="json":
            media,data = "application/json",raw
        elif format=="csv":
            media,data = "text/csv",buf.getvalue()
        elif format=="md":
            media,data = "text/markdown",report
        elif format=="zip":
            archive=io.BytesIO()
            with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as files:
                files.writestr("aggregate.json",raw)
                files.writestr("queue_counts.csv",buf.getvalue())
                files.writestr("report.md",report)
            media,data="application/zip",archive.getvalue()
        else:
            raise Problem("INVALID_FORMAT","导出支持 JSON、CSV、Markdown 和 ZIP",400)
        return Response(data,media_type=media,headers={
            "Content-Disposition":f'attachment; filename="skinguard-ddi-aggregate-{run["id"]}.{format}"'})

    @app.get("/api/runs/{id_}/export")
    def export(id_: str, format: str = "json"):
        run = load(id_)
        if run.get("phase") == 4:
            if format != "json":
                raise Problem("INVALID_FORMAT", "第四阶段批次支持聚合 JSON 导出", 400)
            public = {key: run.get(key) for key in ("phase", "study_mode", "status", "k", "budget", "spent",
                                                     "stop_reason", "human_modified", "phase4_protocol", "phase4_costs")}
            public["queue_counts"] = {name: len(rows) for name, rows in queues(run).items()}
            return Response(json.dumps(public, ensure_ascii=False, indent=2), media_type="application/json",
                            headers={"Content-Disposition": 'attachment; filename="skinguard-phase4-aggregate.json"'})
        if run.get("dataset")=="ddi":
            return export_ddi(run,format)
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

    @app.post("/api/runs/{id_}/medical-inspection")
    def medical_inspection(id_: str, request: Request, body: dict):
        from .phase3_medical import CONCEPT_INTENTS, tool_status
        from .phase2_web import require_versions
        from .runtime import SECOND

        def create(db):
            run = store.get(db, "run", id_)
            require_versions(store.root, run)
            case = next((row for row in run["cases"] if row["id"] == body.get("case_id")), None)
            if (run.get("phase") != 3 or run["dataset"] != "pad" or case is None or case["base"] != 0
                    or SECOND in case["observations"] or case.get("roi") is not None
                    or run["budget"] - run["spent"] < 2):
                raise Problem("PHASE3_INSPECTION_INVALID", "需要尚未运行第二模型且剩余预算至少为 2 的初始阴性病例")
            if body.get("concept_id") not in CONCEPT_INTENTS:
                raise Problem("INTENT_NOT_REGISTERED", "选择一个登记的医学主题", 400)
            if run["mode"] == "real" and not tool_status(store.root)["monet"]:
                raise Problem("MONET_NOT_PREPARED", "MONET 本地权重尚未准备")
            child = transition(run, "branch", {
                "expected_revision": body.get("expected_revision"), "case_id": case["id"],
                "reason": "人工发起 Phase 3 本地证据检查",
            })
            child["spent"] += 2
            child["attempts"] += 2
            job = enqueue(db, "phase3_inspect", {"run_id": child["id"], "case_id": case["id"],
                                                "concept_id": body["concept_id"]})
            child.update(status="inspecting", phase3_job=job["id"])
            store.put(db, "run", run)
            store.put(db, "run", child)
            store.event(db, child["id"], "medical_inspection_queued", visual_cost=2)
            return summary(child)

        return mutate(request, body, create)

    @app.post("/api/runs/{id_}/{operation}")
    def change_run(id_: str, operation: str, request: Request, body: dict):
        def change(db):
            run = store.get(db, "run", id_)
            if operation in {"start","step","resume","branch","seal","evaluate"}:
                from .phase2_web import require_versions
                require_versions(store.root,run)
            if operation == "branch" and run.get("dataset")=="ddi" and body.get("roi"):
                raise Problem("DDI_ROI_DISABLED","DDI 仅允许本地固定预处理审计")
            if operation == "evaluate":
                if not run["sealed"] or run["human_modified"]:
                    raise Problem("EVALUATION_NOT_ALLOWED", "需要封存的自动运行")
                return enqueue(db, "evaluate", {"run_id": id_})
            if operation == "cancel" and run["status"] == "inspecting":
                if body.get("expected_revision") != run["revision"]:
                    raise Problem("STALE_REVISION", "页面版本已变更，请刷新")
                run.update(status="canceled", revision=run["revision"] + 1)
                store.put(db, "run", run)
                store.event(db, run["id"], "cancel")
                return summary(run)
            if operation == "branch" and run.get("phase") == 4:
                from .phase4_strong import STRONG_POLICY
                if run["policy"] == STRONG_POLICY:
                    raise Problem("PHASE4_FIXED_COMPARATOR", "冻结对照仅支持自动运行、暂停及恢复", 409)
            result = transition(run, operation, body)
            if result is not run and run.get("phase") == 4 and body.get("case_id"):
                from .phase4_medical import seen
                child_case = next(case for case in result["cases"] if case["id"] == body["case_id"])
                if body.get("exclude") or body.get("roi"):
                    for receipt in child_case["observations"].values():
                        plan = receipt.get("phase4_plan")
                        if plan:
                            plan["retrieval"].update(status="stale_after_branch", evidence=[], adopted=False)
                dino = seen(child_case).get("predict_second_model")
                child_case["risk"] = dino["score"] if dino else child_case["p"]
            if result is not run and run.get("phase") == 3 and body.get("case_id"):
                from .phase3_medical import invalidate
                from .phase2 import observed_score
                child_case = next(case for case in result["cases"] if case["id"] == body["case_id"])
                if body.get("exclude"):
                    invalidate(child_case, body["exclude"])
                if result["mode"] == "real":
                    ranking = "C2" if child_case.get("medical_inspection") else result["policy"]
                    child_case["risk"] = observed_score(store.root, child_case, ranking)
            store.put(db, "run", run)
            if result is not run:
                action = body.get("next_action")
                if action:
                    allowed = list(COST)
                    if run.get("phase") == 2:
                        from .phase2_web import capabilities
                        allowed = list(capabilities(store.root,run))
                        if run.get("dataset") == "pad":
                            allowed.append("lesion_crop_probe")
                    elif run.get("phase") == 4:
                        allowed = ["predict_second_model", "lesion_crop_probe"]
                    elif run["mode"] == "real":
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
                        "build_corpus", "evaluate", "predict", "phase3_inspect", "phase3_index"}:
            raise Problem("UNKNOWN_JOB", "未知准备任务", 400)
        job = {"id": uid(), "task": task, "status": "queued", "options": options}
        store.put(db, "job", job)
        return job

    @app.post("/api/jobs")
    def new_job(request: Request, body: dict):
        options = body.get("options", {})
        if options or body.get("task") in {"evaluate", "phase3_inspect"}:
            raise Problem("INVALID_REQUEST", "请通过已注册的数据和运行入口启动任务", 400)
        def create(db):
            task = body.get("task")
            if task == "phase3_index":
                from .phase3_medrag import DEFAULT_ROOT
                if not (DEFAULT_ROOT / "statpearls.tar.gz").is_file() or not (DEFAULT_ROOT / "chapters.html").is_file():
                    raise Problem("MEDRAG_SOURCE_UNAVAILABLE", "本地 StatPearls 快照不可用")
                existing = next((job for job in store.list(db, "job") if job["task"] == task
                                 and job["status"] in {"queued", "running"}), None)
                if existing:
                    return existing
            return enqueue(db, task, options)
        return mutate(request, body, create)

    @app.post("/api/jobs/{id_}/cancel")
    def cancel_job(id_: str, request: Request):
        def cancel(db):
            job = store.get(db, "job", id_)
            if job["task"] != "phase3_index" or job["status"] not in {"queued", "running"}:
                raise Problem("INVALID_TRANSITION", "仅可取消排队或运行中的医学索引任务")
            job["status"] = "canceled"
            store.put(db, "job", job)
            store.event(db, id_, "cancel", task=job["task"])
            return job
        return mutate(request, {}, cancel)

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
