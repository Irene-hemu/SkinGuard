# 2026-12-14 Phase 10 清理清单

分支 `dmy-phase10-vlm`，起点 `1d8e152`。所有删除项完整保留在 `origin/skinguard-phase4` 历史中，可随时回滚。

## 一、删除的冗余文档（15 个）

`SKINGUARD_HANDOFF.md`、`SKINGUARD_COMPLETE_HANDOFF.md`、`agent_review_report.md`、`ai-usage.md`、`blockers.md`、`contribution.md`、`data.md`、`demonstration.md`、`environment_report.json`、`failure_analysis.md`、`implementation_plan.md`、`proposal.md`、`report.md`、`report_phase2.md`、`requirements_traceability.md`

## 二、删除的打包残留（4 个）

`phase4/REVIEW_BUNDLE.zip`、`phase4/REVIEW_BUNDLE.sha256`、`phase3/REVIEW_BUNDLE.manifest.json`、`phase3/REVIEW_BUNDLE.sha256`

## 三、删除的死代码与脚本（17 个）

`src/skinguard/core.py`、`tests/test_core.py`、`src/skinguard/phase4_crop.py`、`tests/test_phase4_crop.py`、`src/skinguard/phase4_pilot.py`、`tests/test_phase4_pilot.py`、`scripts/bundle_phase2.py`、`scripts/bundle_phase3.py`、`scripts/bundle_phase4.py`、`scripts/record_phase2.py`、`scripts/render_phase2.py`、`scripts/render_phase3.py`、`scripts/browser_phase2_smoke.py`、`scripts/browser_phase3_smoke.py`、`scripts/browser_phase4_smoke.py`、`scripts/phase4_crop_screen.py`、`scripts/phase4_capacity_pilot.py`

删除前经 AST 扫描确认前三个模块及其测试零活跃引用。`browser_phase4_smoke.py` 原本被 `browser_phase5_smoke.py`、`browser_phase7_smoke.py`、`browser_phase8_smoke.py` 以 `from browser_phase4_smoke import PROJECT` 导入，已把这三个脚本改为直接 `PROJECT = Path(__file__).resolve().parents[1]` 后解除依赖，再删除。

## 四、归档到 scripts/archive/ 的历史脚本（45 个）

按 AST 依赖闭包计算：显式保留 `phase9*`、`verify_*`、`browser_smoke`、`browser_phase5/7/8_smoke`、`phase4_review_packet`、`phase4_review_status` 共 29 个，加上 `tests/` 直接导入的模块作为种子，再取传递闭包，最终顶层保留 67 个，其余 45 个移入 `scripts/archive/`。

核验：顶层 67 个脚本与 `tests/` 全部测试对 `scripts/archive/` 的 import 次数为 0。
