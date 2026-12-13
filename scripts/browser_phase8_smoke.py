"""Check P8 sealed private replay using an isolated loopback-only app instance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import time

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]


def main():
    python = PROJECT / ".runtime/clean-cpu-venv/bin/python"
    origin = "http://127.0.0.1:8898"
    with TemporaryDirectory(dir=PROJECT/".runtime") as root, sync_playwright() as pw:
        (Path(root)/"phase8_p1").symlink_to(PROJECT/".runtime/phase8_p1",target_is_directory=True)
        server = subprocess.Popen([str(python),"-m","uvicorn","skinguard.phase8_replay:factory","--factory",
                                   "--host","127.0.0.1","--port","8898","--log-level","warning"],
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
            page.route("**/*",lambda route: route.continue_() if route.request.url.startswith(origin+"/") else route.abort())
            page.goto(origin+"/static/phase8.html")
            result = page.locator("#trace")
            expect(result).to_contain_text("全量修正")
            expect(page.locator("tbody tr")).to_have_count(9)
            page.locator("#fold").select_option("3")
            page.locator("#rank").fill("26")
            page.locator("button").click()
            expect(result).to_contain_text("边界窗口")
            page.locator("#rank").fill("27")
            page.locator("button").click()
            expect(result).to_contain_text("名次越界")
            assert not errors, errors
            print("PASS Chrome P8 sealed replay: folds 0/3, summary and invalid rank")
            browser.close()
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__=="__main__":
    main()
