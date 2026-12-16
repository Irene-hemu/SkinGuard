import numpy as np
import pytest
from skinguard.replay.base import partition, top


def test_fold_leakage():
    with pytest.raises(ValueError, match="overlap"):
        partition(3, [([0, 1], [1])])
    with pytest.raises(ValueError, match="repeat"):
        partition(2, [([0], [1]), ([0], [1])])


def test_tie_and_pool():
    assert top(np.arange(7)[::-1], np.array([9,1,1,1,1,1,1]), np.arange(7)>0).tolist() == [6,5]
    with pytest.raises(ValueError):
        top(np.arange(1), np.array([np.nan]), np.ones(1))


def test_scheduler_visibility_and_budget():
    from skinguard.replay.schedule import schedule, policy_fixed
    calls = []

    def lookup(i, mask, tool):
        calls.append((i, tool))
        return .2, .3 if tool != "M" else None

    _, spent, trace = schedule([.2]*10, lookup, 17, policy_fixed, 42)
    assert spent == len(calls) == len(set(calls)) == 17
    assert len(trace) == 4
    for slot in trace[0]["state"]["slots"]:
        assert slot["observed"] == {}
        assert set(slot) == {"slot", "initial", "risk", "observed", "available"}
    assert schedule([.1]*10, lookup, 5, lambda state: [], 42)[1] == 0


def test_scheduler_rejects_duplicate_before_lookup():
    from skinguard.replay.schedule import schedule
    with pytest.raises(ValueError, match="slot"):
        schedule([.2]*10, None, 5, lambda state: [{"slot": 1, "tool": "D"}]*2, 42)


def test_gateway_cache_retry_and_drift(tmp_path):
    import httpx
    from skinguard.replay.gateway import Gateway, RETURNED
    waits = []
    calls = []

    def respond(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "90"})
        return httpx.Response(200, json={"model": RETURNED if len(calls)<4 else "changed",
                                        "choices": [{"message":{"content":"50"}}], "usage":{"total_tokens":5}})

    def client():
        return Gateway(tmp_path, "v1", httpx.MockTransport(respond), waits.append)

    assert client().call("B+", [], 1)["content"] == "50"
    assert client().call("B+", [], 1)["content"] == "50"
    client().call("B-", [], 1)
    assert waits == [90] and len(calls) == 3
    with pytest.raises(ValueError, match="backend"):
        client().call("B-", [], 2)
    assert client().db.execute("SELECT count(*),sum(tokens) FROM attempts").fetchone() == (4,15)


def test_reference_leak_and_directions():
    from skinguard.replay.references import verify_refs
    from skinguard.replay.readout import parse, paired, messages, TAILS
    refs = [dict(ddi_id=i, malignant=i%2==0, disease="fixture", skin_tone="34",
                 cosine_sim=.5, b64="image") for i in range(4)]
    with pytest.raises(ValueError, match="leakage"):
        verify_refs(refs, set(range(4)), 2)
    with pytest.raises(ValueError, match="leakage"):
        verify_refs(refs, set(range(3)), 5)
    prefixes = [messages("target", refs, arm)[0]["content"][:-1] for arm in TAILS]
    assert all(p == prefixes[0] for p in prefixes)
    assert "ddi_id" not in str(prefixes)
    values = {}
    for arm, token in [("C+","A"), ("C-","B")]:
        top = [dict(token=t,logprob=-.2 if t == token else -2.2) for t in "AB"]
        values[arm] = parse(arm, dict(logprobs=dict(content=[dict(token=token, top_logprobs=top)])))
    values.update({"B+": parse("B+",dict(content="66")), "B-":parse("B-",dict(content="24"))})
    result = paired(values)
    assert result["hard"] == 1 and result["C1"] == pytest.approx(2) and result["B1mirror"] == 71
    with pytest.raises(ValueError):
        parse("B+", dict(content="risk 45"))


def test_bootstrap_and_ties():
    from skinguard.replay.stats import compare, ranking, tie_keys
    ids = np.arange(10)
    y = (ids < 3).astype(int)
    a = np.zeros(10)
    detail = ranking(a, y, ids, tie_keys(ids))
    assert (detail["hits"], detail["tied"], detail["seats"]) == (2,10,2)
    draws = np.random.default_rng(42).integers(10,size=(100,10))
    result = compare(a,a,y,ids,draws)
    assert result["low"] == result["high"] == result["delta"] == 0


def test_pilot_gate_counts_cases_and_calls():
    from skinguard.replay.trials import score_cases

    class Inputs:
        entries = [dict(index=i, pilot=True) for i in range(20)]

        def payload(self, entry):
            return {arm:entry["index"] for arm in ("B+","B-","C+","C-")}

    class Fixture:
        def __init__(self, censored):
            self.censored = censored
            self.calls = 0

        def call(self, arm, msg, context):
            self.calls += 1
            if arm.startswith("B"):
                return dict(content="50")
            tokens = [dict(token="A", logprob=-.2)]
            if msg >= self.censored:
                tokens.append(dict(token="B", logprob=-2))
            return dict(logprobs=dict(content=[dict(token="A", top_logprobs=tokens)]))

    client = Fixture(1)
    assert len(score_cases(Inputs(),client,True)) == 20 and client.calls == 80
    with pytest.raises(ValueError, match="pilot"):
        score_cases(Inputs(),Fixture(2),True)


def test_end_to_end_without_network(tmp_path):
    import json
    import pandas as pd
    from skinguard.replay.run import execute
    from skinguard.replay.readout import TASK
    from skinguard.replay.schedule import policy_fixed

    class Fixtures:
        entries = [dict(index=i, pilot=i<20) for i in range(651)]

        def payload(self, entry):
            return {arm:entry["index"] for arm in ("B+","B-","C+","C-")}

    class Mock:
        def __init__(self):
            self.calls = 0
            self.turns = 0

        def call(self, arm, msg, context):
            if arm == "A3":
                self.turns += 1
                state = json.loads(msg[-1]["content"][len(TASK):])
                actions = policy_fixed(state) if len(msg) == 1 else []
                return dict(content=json.dumps({"actions":actions}))
            self.calls += 1
            if arm.startswith("B"):
                return dict(content=str(msg%101))
            top = [dict(token="A",logprob=-.2),dict(token="B",logprob=-2.)]
            return dict(logprobs=dict(content=[dict(token="A",top_logprobs=top)]))

    rng = np.random.default_rng(42)
    df = pd.DataFrame(dict(y=rng.integers(0,2,651)))
    fold = np.arange(651)%5+1
    folds = [(np.where(fold!=f)[0],np.where(fold==f)[0]) for f in range(1,6)]
    pool = np.arange(651)<464
    tools = {k:rng.random(651) for k in ["V","D","D0","E0",*map(str,range(8))]}
    client = Mock()
    execute(Fixtures(),client,tools,df,folds,fold,pool,np.resize(["12","34","56"],651),tmp_path,False)
    assert client.calls == 2604 and client.turns == 10
    assert json.loads((tmp_path/"actions.json").read_text())["spent"] == [5]*5
    with np.load(tmp_path/"scheduled.npz") as output:
        assert np.array_equal(output["A3"],output["A2_matched"])
    with np.load(tmp_path/"visual.npz") as output:
        assert set(output.files) == {"B1","B1mirror","C1","C1single","hard","D0","E0","B2","B2E","C2E","D1","D2"}


def test_only_integer_readouts_use_schema(tmp_path):
    import httpx
    import json
    from skinguard.replay.gateway import Gateway, RETURNED
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200,json=dict(model=RETURNED,choices=[dict(message=dict(content="42"))]))

    client = Gateway(tmp_path,"test",httpx.MockTransport(respond))
    for arm in ["B+","B-","C+","C-","A3"]:
        client.call(arm, [], "fixture")
    assert bodies[0]["response_format"] == bodies[1]["response_format"]
    assert bodies[0]["response_format"]["json_schema"]["schema"] == dict(type="integer",minimum=0,maximum=100)
    assert all("response_format" not in b for b in bodies[2:])
