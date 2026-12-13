"""Publish fingerprints only. Never export patient-level results or credentials."""
from phase7_common import Path, filehash, seal
from phase8_core import O, R


def freeze():
    public = [p for p in O.iterdir() if p.name not in {"P8_FROZEN.json", "verification.txt"}]
    source = list(Path("scripts").glob("phase8_*.py")) + [
        Path("scripts/verify_phase8.py"), Path("scripts/browser_phase8_smoke.py"),
        Path("tests/test_phase8.py"), Path("src/skinguard/phase8_replay.py"),
        Path("src/skinguard/web/phase8.html")]
    private = [p for p in R.iterdir() if p.suffix in {".json", ".truth", ".paths", ".end", ".start"}]
    seal(O/"P8_FROZEN.json",dict(
        status="P1_REPAIR_DEVELOPMENT_NEGATIVE_OR_INCONCLUSIVE",
        scope="local predeclared mechanism stop; remote patient branch blocked",
        files={str(p):filehash(p) for p in sorted(public+source+private)},
        model_calls=dict(local=17836,gateway_synthetic=2,gateway_patient=0),
        E4=None,clinical_validation=False,promotion=False))


if __name__=="__main__":
    freeze()
