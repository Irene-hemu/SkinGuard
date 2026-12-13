"""Run the closed schema-validated synthetic global streaming fixture once."""
from pathlib import Path

from skinguard.data import write_json
from skinguard.phase3_synthetic import SyntheticGlobalPolicy


if __name__ == "__main__":
    path = Path("phase3/llm/synthetic_global.json")
    if not path.exists():
        result = SyntheticGlobalPolicy(Path(".runtime")).choose_fixture()
        write_json(path, result)
        print(result["receipt"]["status"], result["receipt"]["code"])
