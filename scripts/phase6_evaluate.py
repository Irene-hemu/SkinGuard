"""Post-seal evaluation. Aggregate only, never expose identifiers."""
from collections import defaultdict, Counter
from phase6_execute import HB

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

from phase4_value import csv_rows
from phase6_history import PRIVATE, REPORT, ROOT, LOCK_NAME
from phase6_prepare import inputs
from phase6_select import states, gap_ci
from phase6_traces import sealed
from skinguard.data import digest, load_json
from skinguard.phase4_value import order
from skinguard.phase6_heads import Head, D, M

CONFIG = digest((REPORT/"protocol_lock.json").read_bytes())
TIME = load_json(REPORT/"timing.json")
COST = [TIME[t]["q25_median_q75"][1] for t in ("D","M")]
SUM = ("N","FN","K","B","spent","captured","remaining_FN","D_attempt","M_attempt",
       "D_success","M_success","D_failed","M_failed","tool_failures","covered","repeat",
       "cache_hits","physical_forwards","queries","api","tokens","screen","wall_time","weighted_seconds")
MEAN = ("brier","ap","auc","log_loss","ece")


def save(name, rows):
    csv_rows(REPORT / ("P0_"+name+".csv"), rows)


def risk(y, p):
    y, p = np.asarray(y), np.asarray(p)
    bins = np.minimum((p*5).astype(int),4)
    loss = -np.mean(np.log(np.clip(np.where(y,p,1-p),1e-6,1)))
    return dict(brier=np.mean((p-y)**2), ap=average_precision_score(y,p) if y.sum() else None,
                auc=roc_auc_score(y,p) if 0 < y.sum() < len(y) else None, log_loss=loss,
                ece=sum(abs((p-y)[bins==b].sum()) for b in range(5))/len(p))


def rates(row):
    row.update(capture_rate=row["captured"]/row["FN"], precision=row["captured"]/row["K"])
    return row


def counts(result, truth, screen):
    actions = [a for step in result["rounds"] for a in step["actions"]]
    attempts = Counter(t for c,t,v in actions)
    failed = Counter(t for c,t,v in actions if v is None)
    covered = len({c for c,t,v in actions})
    fn = sum(truth.values())
    hits = sum(truth[c] for c in result["queue"])
    scores = result["scores"]
    return rates(dict(N=len(truth), FN=fn, K=len(result["queue"]), B=result["budget"],
                      spent=len(actions), captured=hits, remaining_FN=fn-hits,
                      D_attempt=attempts[D], M_attempt=attempts[M], D_failed=failed[D], M_failed=failed[M],
                      D_success=attempts[D]-failed[D], M_success=attempts[M]-failed[M],
                      tool_failures=sum(failed.values()), covered=covered, repeat=len(actions)-covered,
                      cache_hits=len(actions), physical_forwards=0, queries=result["queries"], api=0, tokens=0,
                      screen=screen, wall_time=result["seconds"],
                      weighted_seconds=attempts[D]*COST[0]+attempts[M]*COST[1],
                      **risk([truth[c] for c in scores],list(scores.values()))))


def aggregate(rows):
    assert len(rows) == 4 and len({r["fold"] for r in rows}) == 4
    totals = {k:sum(r[k] for r in rows) for k in SUM}
    assert (totals["N"],totals["FN"],totals["K"]) == (590,81,117)
    for k in MEAN:
        valid = [r for r in rows if r[k] is not None]
        totals[k] = sum(r[k]*r["N"] for r in valid)/sum(r["N"] for r in valid)
    return rates(totals)


def calibration(rows, tags):
    for state in ("all","F","FD","FM","FDM"):
        sample = [r[:4] for r in rows if state == "all" or r[4] == state]
        if not sample:
            continue
        y = np.array([r[3] for r in sample])
        p = np.array([r[2] for r in sample])
        support = len(y)>=30 and min(y.sum(),len(y)-y.sum())>=5
        ci = gap_ci(sample) if support else (None,None)
        gap = np.mean(p-y)
        alarm = bool(support and abs(gap)>.05 and ci[0]*ci[1]>0)
        slope = intercept = None
        if support and np.std(p)>1e-8:
            a = np.clip(p,1e-6,1-1e-6)
            x = np.c_[np.ones(len(p)),np.log(a/(1-a))]
            def objective(beta):
                z = x@beta
                return np.sum(np.logaddexp(0,z)-y*z), x.T@(expit(z)-y)
            fit = minimize(objective,[0.,1.],jac=True)
            if fit.success:
                intercept,slope = fit.x
        for b in range(-1,5):
            mask = np.ones(len(p),bool) if b == -1 else np.minimum((p*5).astype(int),4)==b
            n = int(mask.sum())
            yield dict(**tags,state=state,bin=b,n=n,events=int(y[mask].sum()),
                       mean_p=p[mask].mean() if n else None,rate=y[mask].mean() if n else None,
                       gap=np.mean(p[mask]-y[mask]) if n else None,
                       lo=ci[0] if b==-1 else None,hi=ci[1] if b==-1 else None,
                       alarm=alarm if b==-1 else None,support=support if b==-1 else None,
                       intercept=intercept if b==-1 else None,slope=slope if b==-1 else None)


def snapshots(result, cases, head, truth, tags):
    rounds = result["rounds"]
    for pos in (0, len(rounds)//2, len(rounds)):
        scores = {c:head.score(r,{}) for c,r in cases.items()}
        for step in rounds[:pos]:
            scores.update(step["updates"])
        q = order(scores)[:len(result["queue"])]
        yield dict(**tags,rounds=pos,spent=sum(len(s["actions"]) for s in rounds[:pos]),
                   N=len(scores),FN=sum(truth.values()),K=len(q),captured=sum(truth[c] for c in q),
                   **risk([truth[c] for c in scores],list(scores.values())))


def changes(result, cases, head, truth, tags):
    start = {c:head.score(r,{}) for c,r in cases.items()}
    scores = result["scores"]
    before, after = [{c:i for i,c in enumerate(order(x))} for x in (start,scores)]
    groups = defaultdict(list)
    k = len(result["queue"])
    for c,state in states(result).items():
        groups[state,truth[c]].append(c)
    for (state,y), ids in groups.items():
        yield dict(**tags,state=state,outcome=y,n=len(ids),initial=np.mean([start[c] for c in ids]),
                   final=np.mean([scores[c] for c in ids]),delta=np.mean([scores[c]-start[c] for c in ids]),
                   entered=sum(after[c]<k<=before[c] for c in ids),left=sum(before[c]<k<=after[c] for c in ids),
                   fell_retained=sum(before[c]<after[c]<k for c in ids))


def main():
    cohort = inputs(ROOT, load_json(PRIVATE/"protocol"/LOCK_NAME))
    folds = load_json(ROOT/"phase4/nested_predictions.json")["folds"]
    rows, snaps, transitions, cal, skin = [], [], [], [], []
    groups, samples = defaultdict(list), defaultdict(list)
    for rec, result, cases, models, choice in sealed():
        f, name, policy = rec["fold"],rec["name"],rec["policy"]
        truth = {c:cohort[c]["y"] for c in cases}
        held = folds[f]["outer_hold"]
        values = counts(result, truth, len(held))
        state = states(result)
        standalone = rec["track"] != "curve" and (rec["track"] != "B" or policy in HB or name=="old")
        for label in ([name] if standalone else [])+(["H*"] if name == choice else []):
            tags = dict(track=rec["track"],strategy=f"B{policy:02}",head=label,seed=rec["seed"],
                        percent=rec["percent"],candidate="window" if 18<=policy<=23 else "single",
                        protocol="P0-v1",scope="expanded PAD development",config_hash=CONFIG)
            key = tuple(tags.items())
            detail = dict(**tags,fold=f,actual_head=("F","direct","mean")[policy] if policy<3 else name)
            row = dict(**detail,**values,stop=result["stop"],trace_hash=rec["sha"])
            groups[key].append(row)
            rows.append(row)
            samples[key].extend((f,cohort[c]["cluster"],p,truth[c],state[c]) for c,p in result["scores"].items())
            if rec["track"]=="A":
                head = Head(name,models[name])
                snaps.extend(snapshots(result,cases,head,truth,detail))
                transitions.extend(changes(result,cases,head,truth,detail))
            if label=="H*" and rec["track"]=="B":
                for group in sorted({cohort[c]["group"] for c in held}):
                    ids = {c for c in held if cohort[c]["group"]==group}
                    neg = ids & cases.keys()
                    reviewed = neg.intersection(result["queue"])
                    skin.append(dict(**detail,group=group,malignant=sum(cohort[c]["y"] for c in ids),
                                     negative=len(neg),reviewed=len(reviewed),
                                     residual=sum(truth[c] for c in neg-reviewed)))
    save("BASELINES",rows)
    save("RISK_FIXED_TRACE",snaps)
    save("TRANSITIONS",transitions)
    save("RISK_CLOSED_LOOP",[r for r in rows if r["track"]=="B" and r["strategy"] in
                             ("B03","B06","B11","B17","B19")])
    save("SKIN",skin)
    save("COSTS",[{k:r[k] for k in ("fold","track","strategy","head","seed","percent",*SUM)} for r in rows])
    summaries = []
    for key, group in groups.items():
        tags = dict(key)
        sample = samples[key]
        pooled = risk([r[3] for r in sample],[r[2] for r in sample])
        summaries.append(dict(**tags,**aggregate(group),**{"pooled_"+k:v for k,v in pooled.items()}))
        if tags["track"]!="curve":
            cal.extend(calibration(sample,tags))
    save("BASELINES_SUMMARY",summaries)
    save("RISK_CALIBRATION",cal)
    save("BUDGET_CURVES",[r for r in summaries if r["head"]=="H*" and (r["track"]=="curve" or
                          r["track"]=="B" and r["strategy"] in ("B00","B03","B04","B06","B11","B17","B19"))])
    random = defaultdict(list)
    for r in summaries:
        if r["seed"] is not None:
            random[r["track"],r["strategy"],r["head"],r["percent"]].append(r["captured"])
    distribution = []
    for (track,policy,name,pct), v in random.items():
        assert len(v)==20
        distribution.append(dict(track=track,strategy=policy,head=name,percent=pct,seeds=len(v),FN=81,
                                 mean=np.mean(v),sd=np.std(v,ddof=1),minimum=min(v),maximum=max(v),
                                 q25=np.quantile(v,.25),median=np.median(v),q75=np.quantile(v,.75)))
    save("RANDOM",distribution)
    print(len(rows),len(summaries),len(cal))


if __name__ == "__main__":
    main()
