"""Aggregate-only sealed research replay on the existing local application."""
import csv
from html import escape
from pathlib import Path

from fastapi.responses import HTMLResponse

from .data import resolve_report
from .phase8_replay import factory as previous

_PROJECT = Path(__file__).resolve().parents[2]
REPORT = resolve_report(_PROJECT / "reports/phase9_final_rescue", _PROJECT / "phase9/Final_rescue")


def page():
    names = {"V00":"独立预选", "V01":"S04", "V03":"仅视觉", "V04":"主方案 · S04 + V",
             "V06":"同配方无 V", "V07":"错配 V", "V05":"次要 · S06 + V"}
    with (REPORT/"P9_FUSION.csv").open() as stream:
        rows = {r["arm"]:r for r in csv.DictReader(stream)}
    body = ""
    for key,name in names.items():
        row = rows[key]
        body += (f'<tr><th>{escape(name)}</th><td>{int(row["hits"])}/81</td>'
                 f'<td>{float(row["precision"]):.1%}</td><td>{float(row["ap"]):.3f}</td></tr>')
    return """<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>SkinGuard · P9</title><style>
    body{max-width:46rem;margin:5vh auto;padding:1rem;color:#123e45;font:16px/1.65 system-ui}
    table{width:100%;border-collapse:collapse}td,th{padding:.6rem;border-bottom:1px solid #b7cdce}
    th{text-align:left}td{text-align:right}tbody tr:nth-child(4){background:#ddf5ec}
    </style><a href="/">SkinGuard</a><h1>视觉增量尚不确定</h1>
    <p>590 例初筛阴性，117 个复核名额。主方案比 S04 多 2 例，低于预设的 3 例。
    GPT 病例分支未获放行。停止原 P1 优化。</p>
    <table><thead><tr><th>方案</th><th>捕获</th><th>精确率</th><th>AP</th></tr></thead>
    <tbody>""" + body + """</tbody></table><p>历史开发集。捕获仅表示获得复核机会。
    医学知识增强未评价。</p></html>"""


def factory(root=None):
    app = previous(root)

    @app.get("/phase9", response_class=HTMLResponse)
    def overview():
        return page()

    return app
