"""Launch the frozen replay with transport pacing only, preserving exact request bodies."""
import time
from skinguard.replay import run


class PacedGateway(run.Gateway):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Include previous process activity, including retries. Cache hits never enter the hook.
        last = self.db.execute("SELECT max(started) FROM attempts").fetchone()[0]
        self.after = time.monotonic() + max(0, (last or 0) + 2.60 - time.time())
        self.client.event_hooks["request"].append(self.pace)

    def pace(self, request):
        time.sleep(max(0, self.after - time.monotonic()))
        self.after = time.monotonic() + 2.60


if __name__ == "__main__":
    run.Gateway = PacedGateway
    run.main()
