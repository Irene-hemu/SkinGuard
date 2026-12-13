"""Final one-time archival attestation, after public reports and replay checks."""
from verify_phase9 import private
from phase9_core import *


if __name__=="__main__":
    target = O/"P9_FROZEN.json"
    assert not target.exists()
    paths = [*O.glob("*"),*Path("scripts").glob("phase9_*.py"),
             Path("scripts/verify_phase9.py"),Path("tests/test_phase9.py"),
             Path("src/skinguard/phase9_replay.py"),next(Path("phase9").glob("*Implementation*"))]
    manifest = {str(p):filehash(p) for p in sorted(paths)}
    proof = private()
    assert now()<load(O/"P9_DEADLINE.json")["deadline"]
    seal(target,dict(closed=now(),status="P9_STOP_REDIRECT_NEGATIVE_OR_INCONCLUSIVE",
         HV="INCONCLUSIVE",HG="BLOCKED",knowledge="NOT_EVALUATED",files=manifest,private=proof))
