"""Exercise offline Phase 2 UI on authentic PAD development models."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
from playwright.sync_api import expect, sync_playwright

BASE = Path(__file__).resolve().parents[1]
OUT = BASE/"phase2/ui_acceptance"
ORIGIN = "http://127.0.0.1:8876"


def main(authorized=False):
    runtime = BASE/".runtime"/f"phase2-browser-{time.time_ns()}"
    runtime.mkdir(parents=True)
    OUT.mkdir(parents=True,exist_ok=True)
    in_scope = ("weights","models","data","tool_cache","phase2","corpus.json")
    if authorized:
        in_scope += ("ddi",)
    for path in in_scope:
        (runtime/path).symlink_to(BASE/".runtime"/path)
    env = dict(os.environ,PYTHONPATH=str(BASE/"src"),SKINGUARD_STATE=str(runtime),
               OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="4",
               SKINGUARD_PHASE2_LOCK=str(BASE/"phase2"/("authorized_lock.json" if authorized else "experiment_lock.json")),
               SKINGUARD_PHASE2_LEDGER_ROOT=str(BASE/".runtime"))
    processes = []
    checks = []
    errors = []
    failure = None
    with (runtime/"server.log").open("w") as log:
        try:
            for cmd in (["-m","skinguard.worker","--root",str(runtime)],
                        ["-m","uvicorn","skinguard.api:factory","--factory","--host","127.0.0.1","--port","8876"]):
                processes.append(subprocess.Popen([sys.executable,*cmd],cwd=BASE,env=env,stdout=log,stderr=log))
            import urllib.error
            import urllib.request
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(70):
                try:
                    opener.open(ORIGIN+"/api/health",timeout=1).close()
                    break
                except OSError:
                    time.sleep(.2)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path="/opt/google/chrome/chrome",headless=True,
                                                     args=["--no-sandbox","--disable-dev-shm-usage"])
                page = browser.new_page(viewport={"width":1920,"height":1080})
                page.on("pageerror",lambda error:errors.append(str(error)))
                def confirm(label,condition):
                    assert condition,label
                    checks.append(label)
                    print("PASS",label,flush=True)
                def request(url,body=None):
                    headers={"Connection":"close"}
                    data=None
                    if body is not None:
                        headers.update({"Idempotency-Key":uuid4().hex,"Content-Type":"application/json"})
                        data=json.dumps(body).encode()
                    req=urllib.request.Request(ORIGIN+url,data=data,headers=headers,method="POST" if body is not None else "GET")
                    try:
                        with opener.open(req,timeout=10) as response:
                            return response.status,json.load(response)
                    except urllib.error.HTTPError as exc:
                        return exc.code,json.load(exc)
                def read(url):
                    status,content=request(url)
                    assert status==200,content
                    return content["data"]
                def write(url,body):
                    return request(url,body)[1]
                def state(id_):
                    return read("/api/runs/"+id_)
                def selected():
                    return page.locator("#run-picker").input_value()
                def click(label):
                    page.get_by_role("button",name=label,exact=True).click()
                def wait(test):
                    end=time.monotonic()+35
                    while time.monotonic()<end:
                        if result:=test():
                            return result
                        page.wait_for_timeout(120)
                    raise AssertionError("browser state wait timed out")
                page.goto(ORIGIN)
                config=read("/api/phase2")
                confirm("第二阶段配置和锁可见",bool(config["lock_sha256"]) and config["pad"])
                confirm("配置响应无凭证",not any(key in config for key in ("api_key","key","path")))
                if not authorized:
                    status,rejected = request("/api/runs",{"mode":"real","phase":2,"policy":"LLM","dataset":"pad"})
                    confirm("真实 API 受授权锁约束",status==409 and rejected["error_code"]=="LIVE_LLM_DISABLED")
                else:
                    confirm("已授权锁显示 DDI 与真实 PAD API",config["pad_cloud_authorized"] and config["ddi_ready"])
                expect(page.get_by_role("button",name="创建批次",exact=True)).to_be_enabled(timeout=15000)
                page.locator("#run-form select[name=mode]").select_option("real")
                page.locator("#run-form select[name=phase]").select_option("2")
                page.locator("#run-form select[name=policy]").select_option("Boundary")
                page.locator("#run-form input[name=multiplier]").fill(".25")
                click("创建批次")
                run_id=wait(selected)
                path="/api/runs/"+run_id
                expect(page.locator("#mode")).to_contain_text("PAD Phase 2")
                run=state(run_id)
                confirm("真实 PAD 固定低预算批次",run["phase"]==2 and run["budget"]==16 and run["spent"]==0)
                expect(page.locator("#phase2-candidates")).to_be_visible()
                confirm("候选、边界和预算可见",read(path+"/candidates")["remaining"]==16)
                with FileLock(str(runtime/"worker.lock")):
                    current=state(run_id)
                    queued=write(path+"/start",{"expected_revision":current["revision"]})["data"]
                    paused=write(path+"/pause",{"expected_revision":queued["revision"]})["data"]
                    assert paused["status"]=="paused"
                page.reload()
                expect(page.locator("#status")).to_have_text("已暂停",timeout=15000)
                confirm("刷新恢复同一暂停批次",selected()==run_id)
                click("单步")
                wait(lambda:state(run_id)["status"]=="paused" and state(run_id)["spent"]==1)
                confirm("单步只预留 1 次视觉预算",state(run_id)["spent"]==1)
                queues=read(path+"/review-queue")
                key,case=next((key,c) for key in ("reviews","remaining") for c in queues[key] if c["observations"])
                confirm("实时病例不含参考真值",not any(key in case for key in
                    ("y","truth","group","patient","skin_tone","diagnosis","source")))
                page.locator(f'[data-queue="{key}"]').click()
                page.get_by_role("button",name="打开病例 "+case["id"],exact=True).click()
                expect(page.locator("#branch-form")).to_be_visible()
                page.locator("#branch-form input[name=reason]").fill("Phase 2 browser branch")
                page.locator("#exclude").select_option(next(iter(case["observations"])))
                click("保存人工分支")
                branch=wait(lambda:selected() if selected() and selected()!=run_id else None)
                confirm("人工分支不覆盖自动轨迹",state(branch)["parent_id"]==run_id and state(run_id)["spent"]==1)
                click("继续")
                wait(lambda:state(branch)["status"]=="completed")
                confirm("续跑且未超出共享预算",state(branch)["spent"]<=run["budget"])
                # Reload restores the current run, not the form draft.
                page.locator("#run-form select[name=mode]").select_option("real")
                page.locator("#run-form select[name=phase]").select_option("2")
                page.locator("#run-form select[name=policy]").select_option("Boundary")
                page.locator("#run-form input[name=multiplier]").fill("0")
                click("创建批次")
                zero=wait(lambda:selected() if selected()!=branch else None)
                click("启动")
                wait(lambda:state(zero)["status"]=="completed")
                confirm("B=0 无视觉动作",state(zero)["spent"]==0)
                page.goto(ORIGIN+"/#evaluation")
                expect(page.get_by_role("button",name="封存运行",exact=True)).to_be_enabled()
                click("封存运行")
                wait(lambda:state(zero)["sealed"])
                click("启动评估")
                result=wait(lambda:next((j["result"] for j in read("/api/jobs")
                    if j.get("result") and j["options"].get("run_id")==zero),None))
                confirm("封存后独立评估",result["initial_fn"]==11)
                zipped=page.request.get(ORIGIN+"/api/runs/"+zero+"/export?format=zip")
                confirm("ZIP 导出与结果页可用",zipped.ok and zipped.body()[:2]==b"PK")
                page.screenshot(path=str(OUT/"pad_phase2_results.png"),full_page=True)
                if authorized:
                    page.goto(ORIGIN+"/#workspace")
                    page.locator("#run-form select[name=mode]").select_option("real")
                    page.locator("#run-form select[name=phase]").select_option("2")
                    page.locator("#run-form select[name=policy]").select_option("LLM")
                    page.locator("#run-form input[name=multiplier]").fill(".25")
                    click("创建批次")
                    live=wait(lambda:selected() if selected() and selected()!=zero else None)
                    live_path="/api/runs/"+live
                    with FileLock(str(runtime/"worker.lock")):
                        queued=write(live_path+"/start",{"expected_revision":state(live)["revision"]})["data"]
                        write(live_path+"/pause",{"expected_revision":queued["revision"]})
                    for _ in range(3):
                        expect(page.locator("#status")).to_have_text("已暂停",timeout=15000)
                        before=state(live)["revision"]
                        click("单步")
                        snapshot=wait(lambda:state(live) if state(live)["revision"]>before and
                                      state(live)["status"]=="paused" else None)
                        if snapshot["spent"]:
                            break
                    rows=read(live_path+"/events")
                    confirm("真实校内动作可追溯且通过单步预算",bool(snapshot["spent"]) and
                            any(r["kind"]=="policy_result" and r["data"]["status"]=="ok"
                                and r["data"]["model"]=="deepseek-pro" for r in rows))
                    page.locator("#run-form select[name=dataset]").select_option("ddi")
                    page.locator("#run-form select[name=policy]").select_option("Boundary")
                    click("创建批次")
                    ddi=wait(lambda:selected() if selected() and selected()!=live else None)
                    ddi_path="/api/runs/"+ddi
                    with FileLock(str(runtime/"worker.lock")):
                        queued=write(ddi_path+"/start",{"expected_revision":state(ddi)["revision"]})["data"]
                        write(ddi_path+"/pause",{"expected_revision":queued["revision"]})
                    expect(page.locator("#status")).to_have_text("已暂停",timeout=15000)
                    click("单步")
                    real_ddi=wait(lambda:state(ddi) if state(ddi)["spent"]==1 and
                                  state(ddi)["status"]=="paused" else None)
                    confirm("DDI 本地真实单步",real_ddi["dataset"]=="ddi" and not real_ddi["llm_receipts"])
                browser.close()
                assert not errors,errors
        except Exception as exc:
            failure=type(exc).__name__
            raise
        finally:
            for process in reversed(processes):
                process.terminate()
            for process in processes:
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
            (OUT/("browser_phase2_authorized.json" if authorized else "browser_phase2.json")).write_text(json.dumps({"checked":checks,"count":len(checks),
               "javascript_errors":errors,"failure":failure,"runtime":str(runtime.relative_to(BASE)),
               "scope":"authorized PAD numeric only and local DDI" if authorized else "local PAD"},ensure_ascii=False,indent=2),
               encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--authorized", action="store_true")
    main(parser.parse_args().authorized)
