"""Independent subprocess entry point for a sealed web run."""
import json
import sys

from .evaluation import evaluate_job
from .store import Store

if __name__ == "__main__":
    print(json.dumps(evaluate_job(Store(sys.argv[1]),sys.argv[2]),ensure_ascii=False,allow_nan=False))
