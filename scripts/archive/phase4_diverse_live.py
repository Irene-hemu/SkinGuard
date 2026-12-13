"""Delayed real SSE arm on the gated diverse candidate set. No local decisions."""
from argparse import ArgumentParser
from pathlib import Path
import time

from filelock import FileLock
import httpx

from phase4_diverse import experiment
from skinguard.data import digest, load_json, write_json
from skinguard.phase4_remote import RemoteWindow
from skinguard.phase4_window import NumericStream, PROXY, validate_plan
from skinguard.store import encode


class DelayedStream(NumericStream):
    def __init__(self, lock, start):
        super().__init__(lock, start)
        self.request_cap = 7
        self.token_cap = 7 * 7500
        self.window = RemoteWindow(start, 1800, 90, 2, 1)

    def decide(self, view, index, binding):
        if binding != load_json(Path("phase4/llm/diverse_control.json"))["binding"]:
            raise ValueError("Diverse control changed")
        text = encode(view)
        history = []
        while True:
            fingerprint = digest(encode([binding, index, text, len(history)]).encode())
            prior = self.ledger.lookup(self.scope, fingerprint)
            if prior:
                history.append(prior)
                if prior["code"] != "VALIDATED":
                    continue
            status = self.limiter_status()
            remaining = min(status["global_remaining"]-14, self.request_cap-len(self.receipts()))
            earliest = self.window.opened_at + (1500 if history else 900)
            step = self.window.next(history, now=time.time(), next_allowed_at=max(earliest,status["next_allowed_at"]),
                                    remaining=remaining, hard_block=status["hard_block"])
            if step.status == "commit":
                return validate_plan(encode(history[-1]["action"]), view)
            if step.status == "wait":
                time.sleep(min(10, max(.1, step.resume_at-time.time())))
                continue
            if step.status != "send" or remaining < 6-index:
                raise RuntimeError(step.reason if step.status != "send" else "RETRY_RESERVE")
            self.transport = None
            endpoint, model, key = self._profile()
            self.transport = httpx.AsyncHTTPTransport(proxy=PROXY, trust_env=False, retries=0)
            receipt = self._attempt(endpoint, model, key, text, view, fingerprint, True, 0)
            print("round", index+1, receipt["code"], flush=True)
            if receipt["status"] == "deferred":
                time.sleep(1)
            elif not receipt.get("receipt_id"):
                raise RuntimeError(receipt["code"])


def main():
    out = Path("phase4")
    lock = load_json(out / "policies/diverse_window.json")
    start = load_json(Path(".runtime/phase4/e1_start.json"))
    control = load_json(out / "llm/diverse_control.json")
    if not control["gate"] or start["binding"] != lock["parent_binding"]:
        raise ValueError("Eligibility failure")
    planner = DelayedStream(lock, start["opened"])
    result = {"classification": lock["purpose"], "binding": control["binding"],
              "runner_sha256": digest(Path(__file__).read_bytes()), "physical_forwards": 0}
    print("Delayed arm, elapsed seconds", int(time.time()-start["opened"]), flush=True)
    try:
        result["endpoint"] = experiment(planner)
        result["status"] = "complete"
    except RuntimeError as error:
        result.update(status="incomplete", failure=str(error))
    receipts = planner.receipts()
    result["requests"] = len(receipts)
    result["receipts"] = [{k:r.get(k) for k in ("code","model_actual","http_status","elapsed_ms",
                             "stream_complete","events_seen","reserved_tokens","total_tokens","cost")}
                          for r in receipts]
    write_json(out / "llm/diverse_live.json", result)
    print(result)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--live", action="store_true", required=True)
    parser.parse_args()
    with FileLock(".runtime/phase4/e1.lock", timeout=0):
        main()
