"""Independently recount locked Phase 2 traces from local evaluator-only labels."""
import csv
from pathlib import Path

from phase2_experiment import recipe_key, summary
from skinguard.data import digest,load_json,write_json
from skinguard.evaluation import evaluate
from skinguard.phase2_ddi import load_truth,score_run
from skinguard.runtime import SECOND,STABILITY,queues
from skinguard.store import encode

ROOT=Path(".runtime")
P2=Path("phase2")
FORBIDDEN={"truth","y","group","diagnosis","patient","patient_id","clinical_metadata","path","source","skin_tone","biopsed"}


def verify_run(run,expected):
    assert run["sealed"] and run["seal_hash"] == expected
    canonical=dict(run)
    canonical.pop("seal_hash")
    assert digest(encode(canonical).encode()) == expected
    assert not any(FORBIDDEN & c.keys() for c in run["cases"])
    assert sum(obs["cost"] for case in run["cases"] for obs in case["observations"].values()) == run["spent"]
    assert run["spent"] <= run["budget"]
    assert sum(c["base"]==0 for c in run["cases"]) == len(run["negative"])


def main():
    archive = load_json(P2/"results/receipts.json")
    pad_hash = digest((P2/"experiment_lock.json").read_bytes())
    auth_hash = digest((P2/"authorized_lock.json").read_bytes())
    assert archive["lock_sha256"] == pad_hash
    assert archive["sealed_runs"] == len(archive["runs"])
    truth = load_json(ROOT/"data/truth/internal_test.json")
    with (P2/"results/metrics.csv").open(encoding="utf-8") as f:
        table = {row["seal_hash"]:row for row in csv.DictReader(f)}
    base = None
    for row in archive["runs"]:
        record=load_json(ROOT/"phase2/sealed"/pad_hash/(recipe_key(row["recipe"])+".json"))
        run=record["run"]
        assert record["recipe"]==row["recipe"] and record["config_hash"]==pad_hash
        verify_run(run,row["seal_hash"])
        cohort=[(c["id"],c["p"],c["base"]) for c in run["cases"]]
        base=cohort if base is None else base
        assert base==cohort
        observed=evaluate(run,truth)
        published=table[run["seal_hash"]]
        for key in ("registered","initial_fn","captured_fn","review_count","spent","budget"):
            assert observed[key]==int(published[key]),(key,observed[key],published[key])
    llm=load_json(P2/"results/llm_h2.json")
    assert llm["lock_sha256"]==auth_hash
    matched={}
    for label,metrics in llm["results"].items():
        recipe=[label,.2,.5,[SECOND,STABILITY],0]
        record=load_json(ROOT/"phase2/sealed"/auth_hash/(recipe_key(recipe)+".json"))
        run=record["run"]
        assert record["config_hash"]==auth_hash and record["recipe"]==recipe
        verify_run(run,metrics["seal_hash"])
        assert summary(run,truth)["captured_fn"]==metrics["captured_fn"]
        matched[label]=run
    ddi=load_json(P2/"ddi/run_manifest.json")
    assert ddi["experiment_lock_sha256"]==auth_hash
    reference=load_truth(ROOT,authorized=True)
    with (P2/"ddi/metrics.csv").open(encoding="utf-8") as f:
        table={row["seal_hash"]:row for row in csv.DictReader(f)}
    for record in ddi["recipes"]:
        recipe=(record["strategy"],record["ratio"],record["multiplier"],record["seed"])
        item=load_json(ROOT/"ddi/sealed"/auth_hash/(recipe_key(recipe)+".json"))
        run=item["run"]
        verify_run(run,record["seal_sha256"])
        assert run["dataset"]=="ddi" and not run["llm_receipts"]
        counts=score_run(run,reference)
        for key in ("registered","initial_fn","captured_fn","spent","budget"):
            assert counts[key]==int(table[run["seal_hash"]][key])
    left=matched["LLM"]
    right=matched[llm["comparator"]]
    extracted=lambda run:{c["id"] for c in queues(run)["reviews"]}
    revealed=lambda run:{c["id"]:set(c["observations"]) for c in run["cases"]}
    report={"pad_traces":len(archive["runs"]),"authorized_h2_traces":len(matched),
            "ddi_traces":len(ddi["recipes"]),"locks":{"local":pad_hash,"authorized":auth_hash},
            "h2_topk_equal":extracted(left)==extracted(right),
            "h2_observed_tool_sets_equal":revealed(left)==revealed(right),
            "raw_case_ids_in_report":False}
    write_json(P2/"results/independent_verification.json",report)
    print(encode(report))

if __name__=="__main__":
    main()
