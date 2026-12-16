"""Prepare and verify all image payloads locally before permitting any trial."""
import json
from functools import lru_cache

from .base import ROOT, dataset, dmy, require, sha
from .gateway import digest
from .readout import TAILS, messages, paired, parse
from .references import build


class Inputs:
    def __init__(self):
        self.df, _, _, _, _ = dataset()
        self.entries = json.loads((ROOT / "references.json").read_text())
        self.cohort = json.loads((ROOT / "cohort.json").read_text())
        require(self.entries == build(ROOT / "dmy.npz"), "retrieval drift")
        self.position = {r[0]: i for i,r in enumerate(self.cohort)}

    @lru_cache(maxsize=512)
    def image(self, index, target):
        row = self.cohort[index]
        path = dmy.DDI_ROOT / "Files_files" / self.df.DDI_file[index]
        require(row[3] == sha(path), "raw image mismatch")
        opts = dict(crop=dmy.CROP_BOX) if target else dict(max_side=384, jpeg_quality=90)
        b64, signature = dmy.preprocess_image(path, **opts)
        require(signature == row[4 if target else 5], "encoded image mismatch")
        return b64

    def payload(self, entry):
        target = self.image(entry["index"], True)
        refs = [dict(r, b64=self.image(self.position[r["ddi_id"]], False)) for r in entry["refs"]]
        payloads = {arm:messages(target, refs, arm) for arm in entry["order"]}
        prefix = payloads["C+"][0]["content"][:-1]
        require(len(prefix) == 10 and all(m[0]["content"][:-1] == prefix for m in payloads.values()),
                "different image prefixes")
        return payloads

    def preflight(self):
        count = 0
        for entry in self.entries:
            self.payload(entry)
            count += 1
            if count % 100 == 0:
                print(count, flush=True)
        require(count == 651, "missing cases")
        manifest = {name:sha(ROOT/name) for name in
                    ["cohort.json","references.json","dmy.npz","tools.npz","baseline.json","probabilities.npy"]}
        manifest["tails"] = digest(TAILS)
        path = ROOT / "preflight.json"
        if path.exists():
            require(json.loads(path.read_text()) == manifest, "preflight drift")
        path.write_text(json.dumps(manifest, indent=2))
        print("preflight", sha(path))


def score_cases(inputs, client, pilot):
    selected = [e for e in inputs.entries if e["pilot"] == pilot]
    results = {}
    bad = []
    for entry in selected:
        values = {}
        for arm, msg in inputs.payload(entry).items():
            resp = client.call(arm, msg, digest(entry))
            try:
                values[arm] = parse(arm,resp)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                bad.append((entry["index"],arm))
                if not pilot or len(bad) > 1:
                    raise
        if len(values) == 4:
            results[entry["index"]] = {"scores":paired(values), "detail":values}
        if len(results) and len(results)%10 == 0:
            print("complete",len(results),flush=True)
    clean = sum(all(not r["detail"][a]["censored"] and not r["detail"][a]["abstain"]
                    for a in ("C+","C-")) for r in results.values())
    if pilot:
        require(len(selected) == 20 and len(results) >= 19 and clean >= 19, "pilot threshold")
    require(not bad and len(results) == len(selected), "incomplete pairs, resolve before full analysis")
    return results


if __name__ == "__main__":
    Inputs().preflight()
