"""Package public hashes and private run fingerprints after evaluation."""
from pathlib import Path
from phase7_common import RUN, OUT, filehash, fp, seal, load


def main():
    sources = sorted(Path("scripts").glob("phase7_*.py")) + [
        Path("scripts/verify_phase7_p1.py"),Path("scripts/browser_phase7_smoke.py"),
        Path("tests/test_phase7.py"), Path("src/skinguard/phase7_full_evidence_review.py"),
        Path("src/skinguard/api.py"),Path("src/skinguard/web/phase7.html"),
        Path("src/skinguard/web/index.html")]
    public = sorted(p for p in OUT.iterdir() if p.name not in {"P1_FROZEN.json","verification.txt"})
    receipts = {d:fp({p.name:filehash(p) for p in sorted((RUN/d).glob("*.json"))})
                for d in [f"{prefix}{f}" for prefix in ("fold","diag") for f in range(4)]}
    private = [RUN/f"sealed{f}.json" for f in range(4)] + [RUN/"pairs.json"]
    seal(OUT/"P1_FROZEN.json",dict(status="P1_COMPLETE_DEVELOPMENT_NEGATIVE_OR_INCONCLUSIVE",
          files={str(p):filehash(p) for p in sources+public+private},receipts=receipts,
          comparators={f:[v["visual"],v["independent"]] for f,v in load(OUT/"P1_SELECTION_LOCK.json").items()},
          iterations=4,remote_inference=0,clinical_validation=False,
          preserve="P0 closed. No adoption or promotion. P1 single seed research replay only."))


if __name__=="__main__":
    main()
