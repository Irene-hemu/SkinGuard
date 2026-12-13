"""Phase 8 local-only replay, mounted on top of the frozen app."""
import csv
import json
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from .api import WEB, create_app
from .data import resolve_report

ROOT = Path(__file__).resolve().parents[2]
REPORT = resolve_report(ROOT / "reports/phase8_p1_repair", ROOT / "phase8/P1_repair")


def replay(fold, rank):
    if fold not in range(4) or rank not in range(1, [30,31,33,27][fold]):
        raise HTTPException(404)
    path = ROOT / ".runtime/phase8_p1_repair" / f"rank{fold}.json"
    if not path.is_file():
        raise HTTPException(404)
    d = json.loads(path.read_text())
    key = d["queues"]["named"][rank-1]
    used = d["selected"] == "B" or key in d["window"]
    return dict(architecture=d["selected"], used=used,
                action=d["runs"]["named"][key] if used else None,
                retained=key in d["queues"]["S04"])


def factory(root=None):
    app = create_app(root)

    @app.middleware("http")
    async def link(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" and request.method == "GET" and response.status_code == 200:
            html = (WEB/"index.html").read_text().replace(
                '<a href="/static/phase7.html"', '<a href="/static/phase8.html">P1 · 修复回放</a> <a href="/static/phase7.html"')
            return HTMLResponse(html, headers={"Cache-Control":"no-store","X-Content-Type-Options":"nosniff"})
        return response

    @app.get("/api/phase8")
    def overview():
        with (REPORT/"P8_SUMMARY.csv").open() as stream:
            return list(csv.DictReader(stream))

    @app.get("/api/phase8/{fold}/{rank}")
    def detail(fold: int, rank: int, request: Request):
        if not request.client or request.client.host not in ("127.0.0.1","::1","testclient"):
            raise HTTPException(403)
        return replay(fold,rank)

    return app
