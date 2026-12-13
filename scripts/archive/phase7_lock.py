"""Seal local generation prior to any held-out decision."""
from pathlib import Path
from phase7_common import OUT,RUN,load,seal,filehash
from phase7_agent import schema, SYSTEM, PLAN, FOLLOW, DECIDE


def main():
    probe = load(OUT/"P1_PROBE.json")
    assert probe["projected_5900"]<21600
    files = [Path(f"scripts/phase7_{name}.py") for name in ("common","agent","baselines","run","rag","roles","lock","diagnostics")]
    files += [RUN/f"base{i}.json" for i in range(4)]
    files += [OUT/f"P1_{name}.json" for name in ("PROBE","PROTOCOL_LOCK","SELECTION_LOCK","QUESTION_RESULTS")]
    seal(OUT/"P1_AGENT_SCHEMA.json",dict(files={str(p):filehash(p) for p in files},
        workflow="phase7_full_evidence_review",system=SYSTEM,plan=PLAN,feedback=FOLLOW,decision=DECIDE,
        schemas={f"{stage}_{n}_{m}":schema(stage,n,m) for stage in ("plan","feedback","decision")
                 for n in range(6) for m in (False,True)},
        slot="local envelope only",feedback_rule="only if initial queries; up to one additional query, five unique chapters per panel, S10 uses final decision panel",
        S10="transfer frozen S09 logistic coefficients over A4 panel",
        diagnostics=["A4 masked fixed plan","A1 channel shift +1","A1 hidden M","A1 threshold .1"],
        primary_per_arm_max_calls_including_retries=[1770]*4+[5310]*2,per_call_max_output=384,
        local_only=True,api=0,probed_gpu_mib=36111))


if __name__=="__main__":
    main()
