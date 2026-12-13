"""Check P1 sealed private replay using an isolated loopback-only app instance."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import time

from playwright.sync_api import expect, sync_playwright

PROJECT = Path(__file__).resolve().parents[1]


def main():
    python = PROJECT / ".runtime/clean-cpu-venv/bin/python"
    origin = "http://127.0.0.1:8897"
    with TemporaryDirectory(dir=PROJECT/".runtime") as root, sync_playwright() as pw:
        (Path(root)/"phase7_p1").symlink_to(PROJECT/".runtime/phase7_p1",target_is_directory=True)
        server = subprocess.Popen([str(python),"-m","uvicorn","skinguard.api:factory","--factory",
                                   "--host","127.0.0.1","--port","8897","--log-level","warning"],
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
            page.goto(origin+"/static/phase7.html")
            result = page.locator("#result")
            expect(result).to_contain_text("排名 1 / 148")
            expect(result).to_contain_text("S10")
            expect(result).to_contain_text("StatPearls")
            page.locator("#fold").select_option("3")
            page.locator("#rank").fill("132")
            page.locator("button").click()
            expect(result).to_contain_text("排名 132 / 132")
            page.locator("#rank").fill("133")
            page.locator("button").click()
            expect(result).to_contain_text("排名超出")
            assert not errors, errors
            print("PASS Chrome P1 sealed replay: folds 0/3, S10, references and invalid rank")
            browser.close()
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__=="__main__":
    main()
