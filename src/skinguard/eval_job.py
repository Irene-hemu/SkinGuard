"""Independent subprocess entry point for a sealed web run."""
import json
import sys

from .evaluation import evaluate_job
from .store import Store

if __name__ == "__main__":
    store = Store(sys.argv[1])
    run_id = sys.argv[2]
    with store.connect() as db:
        run = store.get(db,"run",run_id)
    if run.get("dataset") == "ddi":
        from .phase2_ddi import load_truth,score_run
        from .phase2_web import settings
        from .store import Problem
        if not run["sealed"] or run["human_modified"]:
            raise Problem("EVALUATION_NOT_ALLOWED","需要封存自动运行")
        report = score_run(run,load_truth(store.root,authorized=settings(store.root)[1]["ddi_authorized"]))
    else:
        report = evaluate_job(store,run_id)
    print(json.dumps(report,ensure_ascii=False,allow_nan=False))
