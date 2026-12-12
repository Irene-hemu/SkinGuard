"""Chrome acceptance for the genuine PAD local engineering batch."""
import json
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1:8878"


def main():
    output = PROJECT / "phase4/ui_acceptance"
    output.mkdir(exist_ok=True)
    root = PROJECT / ".runtime" / f"phase4-browser-{time.time_ns()}"
    root.mkdir(mode=0o700)
    for name in ("models", "data", "weights", "tool_cache"):
        (root / name).symlink_to(PROJECT / ".runtime" / name)
    (root / "phase3/monet").mkdir(parents=True)
    (root / "phase3/monet/annotation").symlink_to(PROJECT / ".runtime/phase3/monet/annotation")
    vault = root / "phase4/medical_review"
    vault.mkdir(parents=True, mode=0o700)
    (vault / "medrag").symlink_to(PROJECT / ".runtime/phase4/medical_review/medrag")
    (root / "phase4/r1_boundary_head.json").symlink_to(
        PROJECT / ".runtime/phase4/r1_boundary_head.json")
    python = PROJECT / ".runtime/clean-cpu-venv/bin/python"
    env = dict(os.environ, SKINGUARD_STATE=str(root), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", SKINGUARD_TORCH_THREADS="2")
    checks, errors = [], []
    subprocess.run([str(python), "-c", "from pathlib import Path; import sys; "
                    "from skinguard.phase4_review import ReviewStore; ReviewStore(Path(sys.argv[1])).initialize()",
                    str(root)], cwd=PROJECT, env=env, check=True)
    with (root / "server.log").open("w") as log:
        processes = [subprocess.Popen([str(python), *args], cwd=PROJECT, env=env, stdout=log, stderr=log)
                     for args in (("-m", "uvicorn", "skinguard.api:factory", "--factory", "--host", "127.0.0.1",
                                   "--port", "8878"), ("-m", "skinguard.worker", "--root", str(root)))]
        try:
            with sync_playwright() as playwright:
                request = playwright.request.new_context(base_url=ORIGIN)

                def wait_for(test):
                    deadline = time.monotonic() + 35
                    while time.monotonic() < deadline:
                        result = test()
                        if result:
                            return result
                        time.sleep(.15)
                    raise AssertionError("Waiting for browser/server state timed out")

                def healthy():
                    if processes[0].poll() is not None:
                        raise RuntimeError((root / "server.log").read_text())
                    try:
                        return request.get("/api/health", timeout=600).ok
                    except Exception:
                        return False

                wait_for(healthy)
                browser = playwright.chromium.launch(executable_path="/opt/google/chrome/chrome",
                                                     args=["--no-sandbox", "--disable-dev-shm-usage"])
                page = browser.new_page(viewport={"width": 1920, "height": 1080})
                page.on("pageerror", lambda exc: errors.append(str(exc)))

                def read(path):
                    response = request.get(path)
                    assert response.ok, response.text()
                    return response.json()["data"]

                def post(path, data):
                    return request.post(path, headers={"Idempotency-Key": uuid4().hex}, data=data)

                page.goto(ORIGIN + "/#prepare")
                expect(page.locator("#phase4-readiness")).to_contain_text("开发集数值串流已授权")
                assert request.get("/api/phase4/review/monet/template").status == 401
                keys = json.loads((vault / "tokens.json").read_text())
                signed = {"X-SkinGuard-Review": keys["A"]}
                assert request.get("/api/phase4/review/monet/receipt", headers=signed).json()["data"] is None
                template = request.get("/api/phase4/review/monet/template", headers=signed)
                assert template.ok and len(template.text().splitlines()) == 577
                review = page.locator("#phase4-human-review")
                review.locator("summary").click()
                review.locator('[name="key"]').fill(keys["A"])
                review.locator('[name="item"]').fill("MONET-DEV-001")
                with page.expect_request("**/api/phase4/review/monet/image/*"):
                    page.locator("#review-material").click()
                review.locator('[name="key"]').fill("")
                expect(page.locator("#review-item img")).to_be_visible()
                review.locator('[name="kind"]').select_option("medrag")
                review.locator('[name="key"]').fill(keys["A"])
                review.locator('[name="item"]').fill("historical-01")
                with page.expect_request("**/api/phase4/review/medrag/question/*"):
                    page.locator("#review-material").click()
                review.locator('[name="key"]').fill("")
                expect(page.locator("#review-item")).to_contain_text("文献判断")
                checks.append("credential-gated real blind photograph and local evidence; no human answers created")
                candidate = {"phase": 4, "mode": "real", "ratio": .2, "multiplier": .5, "policy": "LLM"}
                assert post("/api/runs", candidate).status == 400
                assert post("/api/runs", candidate | {"policy": "P4-local-engineering", "multiplier": .4}).status == 400
                checks.append("remote policy and invalid budget rejected before execution")
                page.goto(ORIGIN + "/#workspace")
                page.locator("#run-form [name=phase]").select_option("4")
                page.locator("#run-form button[type=submit]").click()
                run_id = wait_for(lambda: page.locator("#run-picker").input_value())
                path = "/api/runs/" + run_id
                assert read(path)["status"] == "draft"
                expect(page.locator("#mode")).to_contain_text("Phase 4 本地工程")
                page.locator('[data-operation="start"]').click()
                page.locator('[data-operation="pause"]').click()

                def paused(run_path):
                    run = read(run_path)
                    return run if run["status"] == "paused" else None

                initial = wait_for(lambda: paused(path))
                page.locator('[data-operation="step"]').click()
                stepped = wait_for(lambda: (r if (r := paused(path)) and r["spent"] == initial["spent"] + 1 else None))
                assert stepped["phase4_costs"]["rag_queries"] >= 1
                checks.append("real PAD automatic retrieval and one-tool single step")
                event = next(event for event in reversed(read(path + "/events")) if event["kind"] == "result")
                case_id = event["data"]["case_id"]
                selected = read(path + "/cases/" + case_id)
                receipt = selected["observations"][event["data"]["action"]]
                assert receipt["status"] == "ok" and receipt["phase4_plan"]["retrieval"]["evidence"]
                page.reload()
                expect(page.locator(f'#run-picker option[value="{run_id}"]')).to_have_count(1)
                page.locator("#run-picker").select_option(run_id)
                expect(page.locator("#budget")).to_contain_text(f"{stepped['spent']} / 33")
                page.locator('[data-operation="resume"]').click()
                complete = wait_for(lambda: (r if (r := read(path))["status"] == "completed" else None))
                assert complete["spent"] == 33 and complete["stop_reason"] == "budget"
                assert complete["phase4_costs"]["api_requests"] == 0 and complete["phase4_costs"]["tool_failures"] == 0
                assert len(read(path + "/review-queue")["reviews"]) == 13
                checks.append("refresh restores run, resume fills 13 slots, hard stop at 33 visual units")
                exported = request.get(path + "/export").json()
                assert exported["spent"] == 33 and "cases" not in exported and case_id not in json.dumps(exported)
                branch_run = post("/api/runs", candidate | {"policy": "P4-local-engineering"}).json()["data"]
                branch_path = "/api/runs/" + branch_run["id"]
                assert post(branch_path + "/start", {"expected_revision": branch_run["revision"]}).ok

                def request_pause():
                    current = read(branch_path)
                    if current["status"] == "paused":
                        return current
                    response = post(branch_path + "/pause", {"expected_revision": current["revision"]})
                    if response.ok:
                        return wait_for(lambda: paused(branch_path))
                    return None

                first = wait_for(request_pause)
                assert post(branch_path + "/step", {"expected_revision": first["revision"]}).ok
                paused_branch = wait_for(lambda: (r if (r := paused(branch_path)) and r["spent"] > first["spent"] else None))
                event = next(e for e in reversed(read(branch_path + "/events")) if e["kind"] == "result")
                case_id = event["data"]["case_id"]
                selected = read(branch_path + "/cases/" + case_id)
                child_response = post(branch_path + "/branch", {"expected_revision": paused_branch["revision"],
                                      "case_id": case_id, "exclude": event["data"]["action"], "reason": "browser control"})
                assert child_response.ok, child_response.text()
                child = child_response.json()["data"]
                branched = read("/api/runs/" + child["id"] + "/cases/" + case_id)
                assert child["spent"] == paused_branch["spent"] and not selected["excluded"]
                assert (branched["observations"][event["data"]["action"]]["phase4_plan"]["retrieval"]["status"]
                        == "stale_after_branch")
                checks.append("branch preserves consumed budget and invalidates evidence; parent observation stays intact")
                page.goto(ORIGIN + "/#workspace")
                page.locator("#run-form [name=phase]").select_option("4")
                page.locator("#run-form [name=policy]").select_option("P4-strong-boundary")
                page.locator("#run-form button[type=submit]").click()
                expect(page.locator("#mode")).to_contain_text("冻结 R1 对照")
                strong_id = wait_for(lambda: (new_id if (new_id := page.locator("#run-picker").input_value())
                                              and new_id != run_id else None))
                strong_path = "/api/runs/" + strong_id
                assert read(strong_path)["policy"] == "P4-strong-boundary"
                page.locator('[data-operation="start"]').click()
                comparator = wait_for(lambda: (r if (r := read(strong_path))["status"] == "completed" else None))
                assert comparator["spent"] == 33 and comparator["stop_reason"] == "budget"
                assert comparator["phase4_costs"]["api_requests"] == comparator["phase4_costs"]["rag_queries"] == 0
                reference_path = PROJECT / ".runtime/phase4/real_strong_comparator.json"
                strong_lock = json.loads((PROJECT / "phase4/policies/strong_web_lock.json").read_text())
                reference_bytes = reference_path.read_bytes()
                assert sha256(reference_bytes).hexdigest() == strong_lock["reference_trace_sha256"]
                reference = json.loads(reference_bytes)
                queue = read(strong_path + "/review-queue")["reviews"]
                assert [row["id"] for row in queue] == reference["queue"]
                steps = [(event["data"]["case_id"], event["data"]["action"], event["data"]["status"] == "ok")
                         for event in read(strong_path + "/events") if event["kind"] == "result"]
                assert [list(step) for step in steps] == reference["trace"]
                checks.append("real browser R1 reproduces all 33 sealed actions and the 13-case reference queue")
                page.goto(ORIGIN + "/#evaluation")
                expect(page.locator("#phase4-results")).to_contain_text("R1_boundary · 38/81")
                expect(page.locator("#phase4-results")).to_contain_text("去重优先 · 37/81")
                expect(page.locator("#phase4-results")).to_contain_text("4 次限流 · 0 个有效计划")
                expect(page.locator("#phase4-results")).to_contain_text("deepseek-pro · 6 次检查覆盖 3 例")
                checks.append("numeric SSE interruption and nested shortlist comparison displayed")
                checks.append("aggregate-only export and locked development comparison")
                assert not errors, errors
                browser.close()
                receipt = {"status": "pass", "checks": checks, "page_errors": errors, "real_pad": True,
                           "formal_medical_llm": False, "final_costs": complete["phase4_costs"],
                           "strong_comparator": {"action_parity": len(steps), "queue_parity": len(queue),
                                                 "study_mode": comparator["study_mode"],
                                                 "lock_sha256": comparator["phase4_protocol"]}}
                (output / "browser_window.json").write_text(json.dumps(receipt, indent=2) + "\n")
        finally:
            for process in processes:
                process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    print(*checks, sep="\n")


if __name__ == "__main__":
    main()
