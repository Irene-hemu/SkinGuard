"""Run the local Chromium acceptance flow using a separate copy of model artifacts."""
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / ".runtime" / "browser-smoke"
ORIGIN = "http://127.0.0.1:8875"
RESULT = PROJECT / "gates" / "P7" / "gate_report.json"


def record_video(page, read, parent, branch_id):
    """Capture live browser frames from the local REAL audit without patient photos."""
    from datetime import datetime
    import imageio_ffmpeg
    page.goto(ORIGIN + "/#workspace")
    page.locator("#run-picker").select_option(branch_id)
    expect(page.locator("#mode")).to_contain_text("REAL")
    target = ROOT / "skinguard-real-1080p.mp4"
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
               "-f","image2pipe","-framerate","4","-i","-",
               "-c:v","libx264","-crf","22","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    recorded = 0
    start = time.monotonic()
    branch = "/api/runs/" + branch_id
    action_frames = {8:"单步",24:"单步",36:"单步",52:"继续"}
    with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL) as video:
        for frame in range(136):
            delay = start + frame/4 - time.monotonic()
            if delay > 0:
                page.wait_for_timeout(delay*1000)
            if frame in action_frames:
                btn = page.get_by_role("button",name=action_frames[frame],exact=True)
                if btn.is_enabled():
                    btn.click(timeout=1000)
            if frame in {72,100}:
                page.locator('[data-queue="remaining"]').click()
            if frame in {88,112}:
                page.locator('[data-queue="reviews"]').click()
            video.stdin.write(page.screenshot(type="jpeg",quality=78))
            recorded += 1
        video.stdin.close()
        assert video.wait(30) == 0
    assert recorded == 136 and time.monotonic()-start > 30
    assert read(branch)["spent"] >= read(parent)["spent"]
    print("RECORDED",target,recorded,"frames",datetime.now().isoformat(timespec="seconds"),flush=True)


def main():
    ROOT.mkdir(exist_ok=True)
    live_state = ROOT / f"run-{time.time_ns()}"
    live_state.mkdir()
    for name in ("models","data"):
        shutil.copytree(PROJECT / ".runtime" / name, live_state / name)
    (live_state / "weights").symlink_to(PROJECT / ".runtime" / "weights",target_is_directory=True)
    shutil.copyfile(PROJECT / ".runtime" / "corpus.json",live_state / "corpus.json")
    env = dict(os.environ,PYTHONPATH=str(PROJECT / "src"),SKINGUARD_STATE=str(live_state),
               OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="4")
    commands = [
        [sys.executable,"-m","skinguard.worker","--root",str(live_state)],
        [sys.executable,"-m","uvicorn","skinguard.api:factory","--factory","--host","127.0.0.1","--port","8875"],
    ]
    receipts = []
    errors = []
    failure = None
    processes = []
    RESULT.parent.mkdir(exist_ok=True,parents=True)
    with (ROOT / "server.log").open("w") as log:
        try:
            for command in commands:
                processes.append(subprocess.Popen(command,cwd=PROJECT,env=env,stdout=log,stderr=log))
            for _ in range(60):
                try:
                    urllib.request.urlopen(ORIGIN + "/api/health",timeout=1).close()
                    break
                except OSError:
                    time.sleep(.25)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path="/opt/google/chrome/chrome",headless=True,
                                                      args=["--no-sandbox","--disable-dev-shm-usage"])
                page = browser.new_page(viewport={"width":1920,"height":1080})
                page.on("pageerror",lambda error:errors.append(str(error)))

                def confirm(name, condition):
                    assert condition, name
                    receipts.append(name)
                    print("PASS",name,flush=True)

                def read(path):
                    response = page.request.get(ORIGIN + path)
                    assert response.ok,response.text()
                    return response.json()["data"]

                def write(path, data):
                    from uuid import uuid4
                    response = page.request.post(ORIGIN + path,data=data,
                                                 headers={"Idempotency-Key":uuid4().hex})
                    assert response.ok,response.text()
                    return response.json()["data"]

                def wait_for(fn, timeout=40):
                    end = time.monotonic() + timeout
                    while time.monotonic() < end:
                        value = fn()
                        if value:
                            return value
                        page.wait_for_timeout(120)
                    raise AssertionError("state wait timed out")

                def click(label):
                    page.get_by_role("button",name=label,exact=True).click()

                def operation(label, id_, target):
                    for _ in range(15):
                        page.wait_for_timeout(140)
                        btn = page.get_by_role("button",name=label,exact=True)
                        before = read("/api/runs/" + id_)["status"]
                        if before == target:
                            return
                        old = read("/api/runs/" + id_)["revision"]
                        if btn.is_enabled():
                            btn.click()
                            page.wait_for_timeout(120)
                            now = read("/api/runs/" + id_)
                            if now["status"] == target or now["revision"] > old:
                                return
                    raise AssertionError("operation did not start: " + label)

                def case_id_from_picker():
                    return page.locator("#run-picker").input_value()

                def job_click(label,task,timeout=90):
                    ids = {j["id"] for j in read("/api/jobs")}
                    click(label)
                    def completed():
                        for j in read("/api/jobs"):
                            if j["task"] == task and j["id"] not in ids and j["status"] in {"completed","failed"}:
                                assert j["status"] == "completed",j
                                return j
                        return None
                    return wait_for(completed,timeout)

                page.goto(ORIGIN + "/#settings")
                expect(page.locator("#worker")).to_contain_text("在线",timeout=10000)
                page.locator("#settings-form input[name=ratio]").fill("0.3")
                click("保存设置")
                expect(page.locator("#notice")).to_contain_text("设置已保存")
                synthetic_secret = "fixture-local-only-314159"
                page.locator("#secret-form input").fill(synthetic_secret)
                click("本地保存密钥")
                expect(page.locator("#secret-form input")).to_have_value("")
                confirm("保存配置且本机密钥不回显",read("/api/config")["preferences"]["ratio"] == .3
                        and synthetic_secret not in json.dumps(read("/api/config"))
                        and synthetic_secret not in page.content())
                page.goto(ORIGIN + "/#prepare")
                confirm("网页数据导入与审计",job_click("数据审计","audit")["result"]["registered"] == 1891)
                confirm("网页患者划分",bool(job_click("患者划分","split")["result"]["split_hash"]))
                trained = job_click("训练分类头","train")
                calibrated = job_click("校准模型","calibrate")
                confirm("网页训练与校准",trained["result"]["base"]["n"] == 744 and
                        calibrated["result"]["base"]["status"] in {"ready","base_operating_point_weak"})
                job_click("生成基础预测","predict")
                page.goto(ORIGIN + "/#workspace")
                click("创建批次")
                wait_for(case_id_from_picker)
                run_id = case_id_from_picker()
                path = "/api/runs/" + run_id
                confirm("创建独立 DEMO 批次",read(path)["mode"] == "demo")
                # A paused run can be prepared through the same REST entry points
                # while UI actions exercise revision-checked step/resume.
                current = read(path)
                write(path + "/start",{"expected_revision":current["revision"]})
                for _ in range(20):
                    current = read(path)
                    try:
                        write(path + "/pause",{"expected_revision":current["revision"]})
                        break
                    except AssertionError:
                        page.wait_for_timeout(60)
                wait_for(lambda:read(path)["status"] == "paused")
                page.reload()
                page.locator("#run-picker").select_option(run_id)
                expect(page.locator("#status")).to_have_text("已暂停")
                confirm("刷新重接并恢复运行状态",read(path)["status"] == "paused")
                previous = read(path)["spent"]
                click("单步")
                wait_for(lambda:read(path)["status"] == "paused" and read(path)["spent"] > previous)
                confirm("单步仅扣一次逻辑推理",read(path)["spent"] == previous + 1)
                # Advance single steps until one case contains evidence.
                queues = read(path + "/review-queue")
                case = next(c for c in queues["reviews"] + queues["remaining"] if c["observations"])
                tab = "reviews" if case in queues["reviews"] else "remaining"
                page.locator(f'[data-queue="{tab}"]').click()
                page.get_by_role("button",name="打开病例 " + case["id"],exact=True).click()
                expect(page.locator("#branch-form")).to_be_visible()
                page.locator("#branch-form input[name=reason]").fill("browser evidence test")
                excluded = next(iter(case["observations"]))
                page.locator("#exclude").select_option(excluded)
                click("保存人工分支")
                branch_id = wait_for(lambda:case_id_from_picker() if case_id_from_picker() != run_id else None)
                branch_path = "/api/runs/" + branch_id
                confirm("人工分支保留原轨迹和已付成本",read(branch_path)["parent_id"] == run_id and
                        read(branch_path)["spent"] == read(path)["spent"])
                new_case = read(branch_path + "/cases/" + case["id"])
                confirm("排除证据产生 stale 记录",new_case["stale"][-1]["status"] == "stale" and
                        excluded not in read(path + "/cases/" + case["id"])["excluded"])
                click("继续")
                wait_for(lambda:read(branch_path)["status"] == "completed")
                confirm("暂停后继续执行",read(branch_path)["status"] == "completed")
                page.locator("#run-form select[name=mode]").select_option("demo")
                click("创建批次")
                auto_id = wait_for(lambda:case_id_from_picker() if case_id_from_picker() != branch_id else None)
                auto = "/api/runs/" + auto_id
                click("启动")
                wait_for(lambda:read(auto)["status"] == "completed")
                confirm("预算耗尽正常结束",read(auto)["spent"] == read(auto)["budget"])
                events = read(auto + "/events")
                confirm("失败病例保留，任务降级继续",any(e["kind"] == "result" and
                         e["data"]["status"] == "failed" for e in events))
                queue = read(auto + "/review-queue")
                any_case = queue["reviews"][0]
                page.locator('[data-queue="reviews"]').click()
                page.get_by_role("button",name="打开病例 " + any_case["id"],exact=True).click()
                click("查找质量依据")
                refs = page.locator('#case-view a[target="_blank"]')
                expect(refs.first).to_be_visible()
                confirm("引用链接指向核验来源",all(href.startswith("https://") for href in
                         refs.evaluate_all("(links) => links.map(link => link.href)")))
                page.goto(ORIGIN + "/#evaluation")
                click("封存运行")
                wait_for(lambda:read(auto)["sealed"])
                click("启动评估")
                job = wait_for(lambda:next((j for j in read("/api/jobs") if j["options"].get("run_id") == auto_id
                                           and j["status"] == "completed"),None))
                confirm("封存后独立评估",job["result"]["mode"] == "demo")
                csv_text = page.request.get(ORIGIN + auto + "/export?format=csv").text()
                data = list(csv.DictReader(io.StringIO(csv_text)))
                confirm("导出与队列一致且保留 DEMO 标记",len(data) == sum(map(len,queue.values())) and
                        {record["mode"] for record in data} == {"demo"})
                assert not errors,errors
                page.goto(ORIGIN + "/#workspace")
                page.locator("#run-picker").select_option(auto_id)
                expect(page.locator("#status")).to_have_text("已封存")
                page.screenshot(path=str(ROOT / "demo-1920.png"))
                page.locator("#run-form select[name=mode]").select_option("real")
                click("创建批次")
                real_id = wait_for(lambda:case_id_from_picker() if case_id_from_picker() != auto_id else None)
                real = "/api/runs/" + real_id
                expect(page.locator("#mode")).to_contain_text("REAL")
                write(real + "/start",{"expected_revision":read(real)["revision"]})
                for _ in range(20):
                    try:
                        write(real + "/pause",{"expected_revision":read(real)["revision"]})
                        break
                    except AssertionError:
                        page.wait_for_timeout(40)
                wait_for(lambda:read(real)["status"] == "paused")
                expect(page.locator("#status")).to_have_text("已暂停")
                start_spent=read(real)["spent"]
                click("单步")
                wait_for(lambda:read(real)["status"] == "paused" and read(real)["spent"] > start_spent)
                results = read(real + "/review-queue")
                found = [(bucket,c) for bucket in ("reviews","remaining") for c in results[bucket]
                         if any(o["status"] == "ok" for o in c["observations"].values())]
                assert found
                bucket, c = found[0]
                page.locator(f'[data-queue="{bucket}"]').click()
                page.get_by_role("button",name="打开病例 " + c["id"],exact=True).click()
                canvas = page.locator("#case-view canvas")
                expect(canvas).to_be_visible()
                box = canvas.bounding_box()
                page.mouse.move(box["x"] + box["width"]*.25,box["y"] + box["height"]*.25)
                page.mouse.down()
                page.mouse.move(box["x"] + box["width"]*.65,box["y"] + box["height"]*.65,steps=4)
                page.mouse.up()
                page.locator("#branch-form input[name=reason]").fill("browser ROI test")
                click("保存人工分支")
                new_id = wait_for(lambda:case_id_from_picker() if case_id_from_picker() != real_id else None)
                new_case = read("/api/runs/" + new_id + "/cases/" + c["id"])
                confirm("REAL 推理与绘制 ROI 分支",new_case["roi"] and new_case["exploratory_roi"]
                        and new_case["base"] == c["base"])
                if "--record" in sys.argv:
                    record_video(page,read,real,new_id)
                browser.close()
        except Exception as exc:
            failure = type(exc).__name__
            raise
        finally:
            for process in reversed(processes):
                process.terminate()
            for process in processes:
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
            RESULT.write_text(json.dumps({"gate":"P7","status":"pass" if len(receipts) >= 15 and not errors and not failure else "partial",
               "passed":receipts,"count":len(receipts),"browser":"Chrome headless 1920×1080",
               "page_errors":errors,"failure":failure,"screenshot":".runtime/browser-smoke/demo-1920.png"},
               ensure_ascii=False,indent=2)+"\n")


if __name__ == "__main__":
    main()
