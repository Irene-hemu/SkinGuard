"""Check the public results panel using an isolated loopback-only app instance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import time

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]


def main():
    python = PROJECT / ".runtime/clean-cpu-venv/bin/python"
    origin = "http://127.0.0.1:8881"
    with TemporaryDirectory(dir=PROJECT/".runtime") as root, sync_playwright() as pw:
        server = subprocess.Popen([str(python),"-m","uvicorn","skinguard.api:factory","--factory",
                                   "--host","127.0.0.1","--port","8881","--log-level","warning"],
                                  cwd=PROJECT,env=dict(os.environ,SKINGUARD_STATE=root))
        try:
            request = pw.request.new_context()
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Isolated app startup failed")
                try:
                    if request.get(origin+"/api/health",timeout=500).ok:
                        break
                except Exception:
                    time.sleep(.15)
            else:
                raise TimeoutError("App not ready")
            browser = pw.chromium.launch(executable_path="/opt/google/chrome/chrome",
                                         args=["--no-sandbox","--disable-dev-shm-usage"])
            page = browser.new_page()
            errors = []
            page.on("pageerror",lambda error: errors.append(str(error)))
            page.goto(origin+"/#evaluation")
            panel = page.locator("#phase5-results")
            expect(panel).to_contain_text("GPT + 检索提示 · 捕获 6/11")
            expect(panel).to_contain_text("GPT · 遮蔽提示 · 捕获 7/11")
            expect(panel).to_contain_text("16 次串流请求 · 14 份有效计划")
            expect(panel.locator("details")).to_have_count(4)
            for item in panel.locator("details").all():
                item.locator("summary").click()
                expect(item.locator("li")).to_have_count(7)
            expect(panel.locator("details").first).to_contain_text("覆盖 24 例")
            assert not errors, errors
            browser.close()
            print("PASS: GPT and rule arms, 28 windows, receipt counts and both GPT endpoints")
        finally:
            server.terminate()
            server.wait(timeout=10)


if __name__ == "__main__":
    main()
