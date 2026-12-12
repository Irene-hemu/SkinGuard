"""Check whether observable focus creates grounded query variation on sealed windows."""
from collections import Counter
from pathlib import Path

import numpy as np

from skinguard.data import digest, load_json, write_json
from skinguard.phase3_medrag import MedRAG
from skinguard.phase4_review import ReviewStore, reviewed_rag_actions
from skinguard.vision import real_cases


def main():
    root = Path(".runtime")
    path = Path("phase4/policies/query_coverage.json")
    lock = load_json(path)
    trace = root / "phase4/window_diagnostic.json"
    if digest(trace.read_bytes()) != lock["parent_trace"]:
        raise ValueError("Unexpected source windows")
    fit, dev = [{r["id"]: r["quality"]["blur"] for r in real_cases(root, split) if r["base"] == 0}
                for split in ("riskfit", "policy_validation")]
    if fit.keys() & dev.keys() or not np.isfinite([*fit.values(), *dev.values()]).all():
        raise ValueError("Invalid focus data")
    cutoff = float(np.quantile(list(fit.values()), lock["focus_quantile"]))
    store = ReviewStore(root)
    reviewed = reviewed_rag_actions(store, development_only=True)
    material = load_json(store.vault / "medrag/local_review_material.json")
    packet = {(e["source_id"], q["source_version"], q["query_intent"])
              for q in material if q["question_id"].startswith("historical-")
              and q["modality"] == "clinical_photo" for e in q["evidence"]}
    report = {"scope": lock["scope"], "lock": digest(path.read_bytes()), "focus_cutoff": cutoff,
              "flagged": sum(v <= cutoff for v in dev.values()), "n": len(dev), "api_calls": 0,
              "retrieval": {}, "controls": {}}
    index = MedRAG()
    for name, run in load_json(trace)["traces"].items():
        counts = Counter()
        mixed = 0
        for window in run["windows"]:
            intents = ["low_image_quality" if dev[c["case"]] <= cutoff else c["intent"]
                       for c in window["candidates"]]
            counts.update(intents)
            mixed += len(set(intents)) > 1
        report["controls"][name] = {"mixed": mixed, "windows": len(run["windows"]), "slots": dict(counts)}
        for intent in counts:
            if intent in report["retrieval"]:
                continue
            result = index.retrieve(intent, "clinical_photo", k=5)
            rows = [e for e in result["evidence"] if e["citation_status"] == "verified"]
            keys = {(e["source_id"], result["corpus_version"], intent) for e in rows}
            report["retrieval"][intent] = {
                "status": result["status"], "requests": result["query_attempts"],
                "verified": len(keys), "historical_packet": len(keys & packet),
                "photo_tagged": sum(e["applicability"] == "clinical_photo" for e in rows),
                "reviewed_tool_links": sum(len(reviewed.get(key, ())) for key in keys)}
    write_json(Path("phase4/llm/query_coverage.json"), report)
    print(report)


if __name__ == "__main__":
    main()
