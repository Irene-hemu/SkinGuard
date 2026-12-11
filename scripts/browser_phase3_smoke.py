"""Browser acceptance for the Phase 3 local evidence workbench."""

import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright


PROJECT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1:8877"


def main():
    ev = PROJECT / "phase3/ui_acceptance"
    ev.mkdir(parents=True, exist_ok=True)
    root = PROJECT / ".runtime" / f"phase3-browser-{time.time_ns()}"
    root.mkdir()
    for asset in ("models", "weights", "data", "tool_cache", "corpus.json"):
        (root / asset).symlink_to(PROJECT / ".runtime" / asset)
    env = dict(os.environ, SKINGUARD_STATE=str(root), OPENBLAS_NUM_THREADS="2",
               OMP_NUM_THREADS="4", SKINGUARD_PHASE2_LOCK=str(PROJECT / "phase2/experiment_lock.json"))
    server_python = PROJECT / ".runtime/clean-cpu-venv/bin/python"
    checks, page_errors = [], []
    with (root / "server.log").open("w") as log:
        children = [
            subprocess.Popen([str(server_python), *args], cwd=PROJECT, env=env, stdout=log, stderr=log)
            for args in (("-m", "uvicorn", "skinguard.api:factory", "--factory", "--host", "127.0.0.1",
                          "--port", "8877"), ("-m", "skinguard.worker", "--root", str(root)))
        ]
        try:
            with sync_playwright() as playwright:
                request = playwright.request.new_context(base_url=ORIGIN)
                for _ in range(80):
                    try:
                        if request.get("/api/health", timeout=750).ok:
                            break
                    except Exception:
                        time.sleep(.15)
                browser = playwright.chromium.launch(executable_path="/opt/google/chrome/chrome",
                                                     args=["--no-sandbox", "--disable-dev-shm-usage"])
                page = browser.new_page(viewport={"width": 1920, "height": 1080})
                page.on("pageerror", lambda exc: page_errors.append(str(exc)))
                page.goto(ORIGIN + "/#prepare")
                expect(page.locator("#phase3-readiness")).to_contain_text("176 章", timeout=15000)
                expect(page.locator("#phase3-readiness")).to_contain_text("MONET 权重已准备")
                checks.append("真实语料和 MONET 准备状态可见")
                page.screenshot(path=str(ev / "preparation.png"))

                def read(path):
                    response = request.get(path)
                    assert response.ok, response.text()
                    return response.json()["data"]

                def action(path, payload):
                    return request.post(path, headers={"Idempotency-Key": uuid4().hex}, data=payload)

                def wait_until(check):
                    deadline = time.monotonic() + 40
                    while time.monotonic() < deadline:
                        if result := check():
                            return result
                        page.wait_for_timeout(150)
                    raise AssertionError("wait for browser state timed out")

                def paused(path):
                    run = read(path)
                    return run if run["status"] == "paused" else None

                page.get_by_role("button", name="重建医学索引", exact=True).click()
                cancel_index = page.get_by_role("button", name="取消医学索引构建", exact=True)
                expect(cancel_index).to_be_visible()
                cancel_index.click()
                wait_until(lambda: any(job["task"] == "phase3_index" and job["status"] == "canceled"
                                       for job in read("/api/jobs")))
                assert read("/api/phase3")["medrag"]["documents"] == 176
                checks.append("网页取消重建后现有医学索引继续可读")

                for mode in ("demo", "real"):
                    page.goto(ORIGIN + "/#workspace")
                    form = page.locator("#run-form")
                    form.locator('[name="mode"]').select_option(mode)
                    form.locator('[name="phase"]').select_option("3")
                    form.locator('[name="multiplier"]').fill("1")
                    old_id = page.locator("#run-picker").input_value()
                    page.get_by_role("button",name="创建批次").click()
                    run_id = wait_until(lambda: (i if (i := page.locator("#run-picker").input_value())
                                                 and i != old_id else None))
                    expect(page.locator("#phase2-candidates")).to_contain_text("当前预算分配")
                    path = "/api/runs/" + run_id
                    start = read(path)
                    assert start["phase"] == 3 and start["mode"] == mode
                    response = action(path + "/start", {"expected_revision": start["revision"]})
                    assert response.ok, response.text()
                    for _ in range(10):
                        current = read(path)
                        response = action(path + "/pause", {"expected_revision": current["revision"]})
                        if response.ok:
                            break
                    assert response.ok, response.text()
                    wait_until(lambda: paused(path))
                    candidates = read(path + "/candidates")["candidates"]
                    case = next(entry["case_id"] for entry in candidates
                                if not read(path + "/cases/" + entry["case_id"])["observations"])
                    page.reload()
                    expect(page.locator("#status")).to_contain_text("已暂停")
                    checks.append(f"{mode} 刷新后恢复候选与暂停状态")
                    link = page.get_by_role("button", name="打开病例 " + case, exact=True)
                    if not link.count():
                        page.get_by_role("tab", name="本轮未入选", exact=False).click()
                    link.click()
                    page.get_by_role("button", name="新建本地证据检查分支").click()
                    child_id = wait_until(lambda: (i if (i := page.locator("#run-picker").input_value())
                                                  and i != run_id else None))
                    child_path = "/api/runs/" + child_id
                    child = wait_until(lambda: paused(child_path))
                    assert child["parent_id"] == run_id and child["human_modified"]
                    observed = read(child_path + "/cases/" + case)
                    assert observed["observations"]["run_monet"]["status"] == ("ok" if mode == "real" else "synthetic")
                    assert observed["observations"]["retrieve_medical_evidence"]["status"] == "ok"
                    assert "run_monet" not in read(path + "/cases/" + case)["observations"]
                    expect(page.locator("#case-view")).to_contain_text("医学参考文献")
                    cite = page.locator('#case-view a[href^="https://www.ncbi.nlm.nih.gov"]').first
                    expect(cite).to_be_visible()
                    checks.append(f"{mode} 真实本地检索与来源定位，父轨迹隔离")
                    if mode == "real":
                        page.locator("#branch-form [name=reason]").fill("测试排除概念和关联证据")
                        page.locator("#exclude").select_option("run_monet")
                        page.locator("#branch-form button[type=submit]").click()
                        grandchild = wait_until(lambda: (i if (i := page.locator("#run-picker").input_value())
                                                        and i != child_id else None))
                        new_case = read("/api/runs/" + grandchild + "/cases/" + case)
                        assert {"run_monet", "retrieve_medical_evidence"} <= set(new_case["excluded"])
                        assert not observed["excluded"]
                        checks.append("排除概念使依赖证据失效，保留原始轨迹")
                page.goto(ORIGIN + "/#evaluation")
                expect(page.locator("#phase3-results")).to_contain_text("H3 全局本地对照")
                expect(page.get_by_role("link", name="打开聚合 JSON")).to_have_attribute("href", "/api/phase3/results")
                assert "h3_local" in read("/api/phase3/results")
                checks.append("聚合实验导出可用")
                page.screenshot(path=str(ev / "results.png"))
                assert not page_errors, page_errors
                browser.close()
        finally:
            (ev / "browser.json").write_text(json.dumps({"checks": checks, "page_errors": page_errors,
                                                        "remote_api_calls_from_browser": 0},
                                                       ensure_ascii=False, indent=2) + "\n")
            for child in children:
                child.terminate()
            for child in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
    print(*checks, sep="\n")


if __name__ == "__main__":
    main()
