"""Bounded actual PAD development pilot and locked exploratory H2 run."""
import argparse
from collections import Counter
from pathlib import Path

from phase2_experiment import OUT,ROOT,gate,require_lock,summary,csv_file,run_receipt
from skinguard.data import digest,load_json,write_json
from skinguard.evaluation import paired_interval
from skinguard.phase2 import run_policy
from skinguard.phase2_provider import LivePolicy
from skinguard.runtime import SECOND,STABILITY,queues
from skinguard.store import Problem,encode


class WithCircuitBreaker:
    def __init__(self,client):
        self.client = client
        self.previous = None
        self.repeat = 0
        self.open = False

    def choose(self,case,run,candidates):
        if self.open:
            return None,{"status":"blocked","code":"CIRCUIT_OPEN","request_sent":False}
        action,receipt = self.client.choose(case,run,candidates)
        if receipt["status"]=="ok":
            self.previous,self.repeat = None,0
        elif receipt["status"]=="budget_exhausted":
            self.open = True
        elif receipt.get("request_sent"):
            code = receipt["code"]
            self.repeat = self.repeat + 1 if self.previous==code else 1
            self.previous = code
            if self.repeat>=2:
                self.open = True
        return action,receipt


def experiment_cases(split):
    from skinguard.vision import real_cases
    return real_cases(ROOT,split,formal=True)


def report_receipts(receipts):
    sent = [r for r in receipts if r.get("request_sent")]
    tokens = [r["total_tokens"] for r in sent if r.get("total_tokens") is not None]
    return {"requests_reserved_and_attempted":len(sent),
            "valid_actual_responses":sum(r["status"]=="ok" for r in sent),
            "http_responses":sum(r.get("http_status") is not None for r in sent),
            "fallback_or_blocked":sum(r["status"]!="ok" for r in receipts),
            "decision_codes":dict(Counter(r["code"] for r in receipts)),
            "models":sorted({r["model_actual"] for r in sent if r.get("model_actual")}),
            "tokens_reported_sum":sum(tokens) if tokens else None,
            "usage_reported_requests":len(tokens),"cost":"unknown"}


def private_record(run,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    write_json(path,run)


def public_decisions(run,out):
    items = []
    for ticket in run["llm_receipts"]:
        fields = {"status","receipt_id","provider_receipt","request_sent","replayed","model_actual",
                  "http_status","elapsed_ms","total_tokens","prompt_tokens","completion_tokens",
                  "code","action","reason_code","prompt_sha256","schema_sha256"}
        items.append({k:v for k,v in ticket.items() if k in fields})
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(encode(row)+"\n" for row in items),encoding="utf-8")


def run_client(namespace,cap,global_cap,profile):
    return WithCircuitBreaker(LivePolicy(ROOT,namespace,request_cap=cap,profile_index=profile,
                              authorized=True,global_request_cap=global_cap,global_token_cap=global_cap*7500))


def dev_pilot(cap):
    p = ROOT/"phase2/llm_dev/sealed.json"
    if p.exists():
        run = load_json(p)
    else:
        run = run_policy(ROOT,experiment_cases("policy_validation"),"LLM",.2,.5,
                         live=run_client("phase2-pad-dev",24,cap,0))
        private_record(run,p)
    truth = load_json(ROOT/"data/truth/policy_validation.json")
    status = report_receipts(run["llm_receipts"])
    result = summary(run,truth)
    result.pop("groups",None)
    receipt = status | {"evaluation":result,"seal_sha256":run["seal_hash"],
                       "privacy":"PAD rounded numerical features and ephemeral tokens only"}
    public_decisions(run,OUT/"llm/pilot_receipts.jsonl")
    write_json(OUT/"llm/pilot_summary.json",receipt)
    smoke = load_json(OUT/"llm/fifth_synthetic_smoke.json")
    gate("G11","pass" if status["valid_actual_responses"] >= 20 and result["case_coverage"] else "partial",
         smoke="phase2/llm/smoke_receipts.jsonl",pilot="phase2/llm/pilot_summary.json",
         synthetic_attempts=smoke["total_attempts"],synthetic_validated=smoke["valid_responses"],
         real_local_tool_actions=result["attempts"],**status)
    print(encode(receipt))


def test_h2():
    lock,hash_ = require_lock()
    config = lock["h2"]
    if not config["authorized_numeric_pad"]:
        raise Problem("PAD_CLOUD_BLOCKED","锁未启用 PAD 摘要请求")
    cases = experiment_cases("internal_test")
    case_ids = digest(encode([(c["id"],c["base"],c["p"]) for c in cases]).encode())
    directory = ROOT/"phase2/sealed"/hash_
    ratios = (config["main"]["ratio"],config["main"]["multiplier"])
    recipes = [config["selected"],config["matched"],"LLM"]
    results = {}
    for name in dict.fromkeys(recipes):
        recipe = [name,*ratios,[SECOND,STABILITY],0]
        live = (run_client("phase2-pad-test",config["formal_limit"],config["approved_request_cap"],
                           config["profile_index"]) if name=="LLM" else None)
        results[name] = run_receipt(directory,recipe,case_ids,hash_,lambda:run_policy(ROOT,cases,name,*ratios,live=live))
    y = load_json(ROOT/"data/truth/internal_test.json")
    table = {name:summary(run,y) for name,run in results.items()}
    counts = report_receipts(results["LLM"]["llm_receipts"])
    table["LLM"].update(llm_requests=counts["requests_reserved_and_attempted"],
                        llm_tokens=counts["tokens_reported_sum"])
    ci = {}
    for baseline in set(recipes)-{"LLM"}:
        interval = paired_interval(results["LLM"],results[baseline],y)
        a = table["LLM"]["capture"]
        b = table[baseline]["capture"]
        ci[baseline] = {"difference":None if a is None or b is None else a-b,**interval}
    selected = ci[config["selected"]]
    diff = selected["difference"]
    lower = (selected["capture_delta_ci95"] or [None])[0]
    if counts["valid_actual_responses"]==0:
        state = "blocked_no_valid_live_response"
    elif diff is None:
        state = "uncertain_zero_denominator"
    elif diff < config["min_gain_pp"]/100:
        state = "not_supported_under_main_budget"
    elif lower is None or lower<=0:
        state = "uncertain_interval"
    else:
        state = "supported_exploratory_only"
    output = {"scope":"exploratory_previously_unblinded_pad","lock_sha256":hash_,"H2":state,
              "counts":counts,"results":table,"paired":ci,"comparator":config["selected"],
              "one_actual_repeat":True,"shortlist_lead_chosen_locally":True}
    csv_file(OUT/"results/llm_costs.csv",[
        {k:v for k,v in row.items() if k in {"policy","budget","spent","physical_forwards","llm_http_attempts",
                                          "llm_fallback_decisions","llm_tokens_known","tool_seconds","cache_hits"}}
        for row in table.values()])
    public_decisions(results["LLM"],OUT/"llm/h2_receipts.jsonl")
    write_json(OUT/"results/llm_h2.json",output)
    gate("G15","pass" if counts["valid_actual_responses"] else "blocked",
         PAD="exploratory_previously_unblinded",H2=state,lock_sha256=hash_,counts=counts)
    print(encode({"H2":state,"table":{name:val["captured_fn"] for name,val in table.items()},"counts":counts}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","test"))
    parser.add_argument("--global-cap",type=int,default=110)
    args=parser.parse_args()
    dev_pilot(args.global_cap) if args.stage=="pilot" else test_h2()
