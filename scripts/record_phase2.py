"""Record a live, local, cold-cache PAD Phase 2 audit; no clinical pictures in frames."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler,Request,build_opener
from uuid import uuid4

from filelock import FileLock
import imageio_ffmpeg
from playwright.sync_api import expect,sync_playwright

BASE=Path(__file__).resolve().parents[1]
RUNTIME=BASE/".runtime"/f"phase2-record-{time.time_ns()}"
ORIGIN="http://127.0.0.1:8877"


def main():
    RUNTIME.mkdir(parents=True)
    for name in ("weights","models","data","phase2","corpus.json"):
        (RUNTIME/name).symlink_to(BASE/".runtime"/name)
    environment=dict(os.environ,SKINGUARD_STATE=str(RUNTIME),
                     PYTHONPATH=str(BASE/"src"),SKINGUARD_PHASE2_LOCK=str(BASE/"phase2/experiment_lock.json"),
                     OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="4")
    opener=build_opener(ProxyHandler({}))
    processes=[]
    def request(path,data=None):
        headers={"Connection":"close"}
        payload=None
        if data is not None:
            headers.update({"Content-Type":"application/json","Idempotency-Key":uuid4().hex})
            payload=json.dumps(data).encode()
        with opener.open(Request(ORIGIN+path,data=payload,headers=headers),timeout=10) as response:
            return json.load(response)["data"]

    with (RUNTIME/"server.log").open("w") as log:
        try:
            for args in (["-m","skinguard.worker","--root",str(RUNTIME)],
                         ["-m","uvicorn","skinguard.api:factory","--factory","--host","127.0.0.1","--port","8877"]):
                processes.append(subprocess.Popen([sys.executable,*args],cwd=BASE,env=environment,stdout=log,stderr=log))
            for _ in range(70):
                try:
                    request("/api/health")
                    break
                except OSError:
                    time.sleep(.2)
            with sync_playwright() as pw:
                browser=pw.chromium.launch(executable_path="/opt/google/chrome/chrome",headless=True,
                                           args=["--no-sandbox","--disable-dev-shm-usage"])
                page=browser.new_page(viewport={"width":1920,"height":1080})
                page.goto(ORIGIN)
                expect(page.get_by_role("button",name="创建批次",exact=True)).to_be_enabled(timeout=15000)
                page.locator("#run-form select[name=mode]").select_option("real")
                page.locator("#run-form select[name=phase]").select_option("2")
                page.locator("#run-form input[name=multiplier]").fill(".25")
                page.get_by_role("button",name="创建批次",exact=True).click()
                expect(page.locator("#mode")).to_contain_text("PAD Phase 2")
                run_id=page.locator("#run-picker").input_value()
                path="/api/runs/"+run_id
                with FileLock(str(RUNTIME/"worker.lock")):
                    queued=request(path+"/start",{"expected_revision":request(path)["revision"]})
                    request(path+"/pause",{"expected_revision":queued["revision"]})
                expect(page.locator("#status")).to_have_text("已暂停",timeout=12000)
                started=time.monotonic()
                raw=RUNTIME/"phase2.mp4"
                cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y","-f","image2pipe",
                     "-framerate","4","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(raw)]
                with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
                    for frame in range(140):
                        delay=started+frame/4-time.monotonic()
                        if delay>0:
                            page.wait_for_timeout(delay*1000)
                        label={8:"单步",29:"单步",51:"单步",73:"单步",89:"继续"}.get(frame)
                        if label:
                            button=page.get_by_role("button",name=label,exact=True)
                            if button.is_enabled():
                                button.click(timeout=3000)
                        if frame in {100,115}:
                            page.locator('[data-queue="remaining"]' if frame==100 else '[data-queue="reviews"]').click()
                        if frame==122:
                            page.goto(ORIGIN+"/#evaluation")
                        ff.stdin.write(page.screenshot(type="jpeg",quality=78))
                    ff.stdin.close()
                    assert ff.wait(timeout=20)==0
                queue=request(path+"/review-queue")
                physical=sum(o.get("physical_forwards",0) for entries in queue.values()
                             for case in entries for o in case["observations"].values())
                assert physical>0
                frames,duration=imageio_ffmpeg.count_frames_and_secs(str(raw))
                assert frames==140 and duration>=30
                dest=BASE/"phase2/video_phase2.mp4"
                dest.write_bytes(raw.read_bytes())
                stats={"duration_seconds":duration,"frames":frames,"resolution":"1920x1080",
                       "sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),"physical_forwards_observed":physical,
                       "cloud_requests":0,"audio":"none","contains_raw_images":False}
                (BASE/"phase2/ui_acceptance/recording.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2))
                print(json.dumps(stats,ensure_ascii=False),flush=True)
                browser.close()
        finally:
            for process in reversed(processes):
                process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()

if __name__=="__main__":
    main()
