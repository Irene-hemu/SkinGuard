"""Paired five-image trials. Only the instruction tail differs."""
import json
import math
import re

from skinguard import vlm_audit as vlm
from .base import require
from .schedule import validate

INTEGER = (" Comparative research priority only, not a clinical diagnosis. "
           "Output ONLY one integer from 0 to 100. ")
TAILS = {
    "B+": f"0: {vlm._OPT_NOT_SUPPORT}. 100: {vlm._OPT_WARRANTED}." + INTEGER,
    "B-": f"0: {vlm._OPT_WARRANTED}. 100: {vlm._OPT_NOT_SUPPORT}." + INTEGER,
    "C+": vlm._PROMPT_PASS1,
    "C-": vlm._PROMPT_PASS2,
}
TASK = """Allocate extra checks to prioritize missed malignancies in a research review queue.
Slots are temporary, sorted by distance to the review boundary. Higher initial and current
risk mean higher priority. V is the ViT score, D the DINOv2 score, M is a MONET concept
vector incorporated into current risk. Each costs one check. Select up to five distinct
slots, one available tool each, within the remaining budget. Stop with an empty list.
Return only JSON of the form {"actions":[{"slot":1,"tool":"V"}]}.
"""


def messages(target, refs, arm):
    require(len(refs) == 4 and [r["malignant"] for r in refs] == [True,False,True,False], "reference order")
    return vlm._caserag_messages(target, refs, TAILS[arm], True)


def parse(arm, response):
    if arm.startswith("B"):
        text = response["content"].strip()
        require(re.fullmatch(r"100|[1-9]?[0-9]", text) is not None, "invalid integer")
        return dict(value=int(text))
    a, b, censored, abstain = vlm._extract_ab_logprobs(response)
    require(math.isfinite(a-b), "invalid odds")
    first = response["logprobs"]["content"][0]["token"].strip()
    hard = float(first == ("A" if arm == "C+" else "B")) if first in ("A","B") else .5
    return dict(value=a-b if arm == "C+" else b-a, censored=censored, abstain=abstain,
                hard=hard, other=first not in ("A","B"))


def paired(values):
    return {"B1": values["B+"]["value"],
            "B1mirror": (values["B+"]["value"] + 100 - values["B-"]["value"])/2,
            "C1single": values["C+"]["value"],
            "C1": (values["C+"]["value"] + values["C-"]["value"])/2,
            "hard": (values["C+"]["hard"] + values["C-"]["hard"])/2}


def choose(client, state, context, history=()):
    prompt = [*history, dict(role="user", content=TASK + json.dumps(state))]
    for i in range(2):
        answer = client.call("A3" if not i else "A3-repair", prompt, context)["content"]
        try:
            obj = json.loads(answer)
            require(type(obj) is dict and set(obj) == {"actions"}, "schema")
            validate(obj["actions"], state)
            return obj["actions"]
        except (ValueError, TypeError):
            if i:
                raise
            prompt += [dict(role="assistant", content=answer),
                       dict(role="user", content="Invalid action format or unavailable action. Retry using the exact schema and current slots.")]


def synthetic():
    import subprocess
    from PIL import Image
    from .base import ROOT
    from .gateway import Gateway, digest
    version = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    require(not subprocess.check_output(["git","status","--porcelain"]), "commit before preflight")
    directory = ROOT / "synthetic-v3"
    directory.mkdir(exist_ok=True)
    client = Gateway(directory, "synthetic-" + digest([TAILS,TASK]))
    pictures = [vlm.preprocess_image(Image.new("RGB", (size,size), color), max_side=size,
                                     jpeg_quality=95 if size == 512 else 90)[0]
                for size,color in zip([384]*4+[512], ["purple","blue","gray","yellow","orange"])]
    refs = [dict(b64=p, malignant=i%2==0, disease="synthetic", skin_tone="12", cosine_sim=.5)
            for i,p in enumerate(pictures[:4])]
    values = {}
    for arm in TAILS:
        msg = messages(pictures[-1], refs, arm)
        response = client.call(arm, msg, "fixture")
        require(client.call(arm, msg, "fixture") == response, "cache")
        values[arm] = parse(arm, response)
        print(arm, values[arm], flush=True)
    require(all(not values[a]["abstain"] and not values[a]["censored"] for a in ("C+","C-")),
            "invalid synthetic logprobs")
    print(paired(values))
    state = dict(remaining=2, slots=[dict(slot=1, initial=.2, risk=.2, observed={}, available=["D"])])
    actions = choose(client, state, "fixture")
    require(actions == [dict(slot=1, tool="D")], "synthetic action")
    history = [dict(role="user", content=TASK + json.dumps(state)),
               dict(role="assistant", content=json.dumps({"actions":actions}))]
    state = dict(remaining=1, slots=[dict(slot=1, initial=.2, risk=.25, observed={"D":.4}, available=["M"])])
    require(choose(client, state, "fixture", history) == [dict(slot=1,tool="M")], "second action")
    (ROOT/"synthetic_pass.json").write_text(json.dumps(dict(version=version, values=values)))
    print(client.db.execute("SELECT COUNT(*), SUM(tokens) FROM attempts").fetchone())


if __name__ == "__main__":
    synthetic()
