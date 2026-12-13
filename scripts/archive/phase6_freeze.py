"""Snapshot immutable private model receipts and public development evidence."""
from pathlib import Path
from subprocess import check_output

from phase6_history import REPORT, PRIVATE
from skinguard.data import digest, load_json, write_json


def main():
    sources = [*Path("scripts").glob("phase6_*.py"), Path("scripts/verify_phase6.py"),
               *Path("src/skinguard").glob("phase6_*.py"), Path("tests/test_phase6.py")]
    code = check_output(["git", "log", "-1", "--format=%H", "--", *map(str,sources)],text=True).strip()
    if not code or any(check_output(["git","show",code+":"+str(p)])!=p.read_bytes() for p in sources):
        raise ValueError("Run from committed source")
    path = REPORT/"frozen.json"
    artifacts = [p for p in REPORT.iterdir() if p.is_file() and p!=path]
    artifacts += list((PRIVATE/"selection").glob("*.json"))
    artifacts += [PRIVATE/p for p in ("history.json","captures.json","old_heads.json")]
    artifacts += [Path("phase6/SkinGuard_Phase6_P0_Implementation.md")]
    for run in ("run1","check1"):
        artifacts.extend((PRIVATE/run).glob("*/heads.json"))
    for name in ("run1","check1"):
        assert load_json(REPORT/(name+"_seal.json"))["api"]==0
    config = dict(version="P0-v1",base=load_json(REPORT/"data_audit.json")["commit"],code=code,
                  data="PAD expanded four-fold development only",main="run1",repeat="check1",
                  choices={f:r["choice"] for f,r in load_json(REPORT/"selection_lock.json")["folds"].items()},
                  protected=["historical R1_boundary","historical empty","B06","B19","B17","B03","B04","B14"],
                  model_template=".runtime/phase6_p0/run1/{fold}/heads.json",
                  training="phase6_prepare -> phase6_select -> phase6_fallback -> phase6_execute",
                  files={str(p):digest(p.read_bytes()) for p in sources+artifacts})
    if path.exists() and load_json(path)!=config:
        raise ValueError("Freeze exists, use a new version for changed artifacts")
    write_json(path,config)


if __name__=="__main__":
    main()
