import json
import pytest

from skinguard.policy import context, schema, synthetic_decision, validate_decision
from skinguard.runtime import SECOND, make_run, demo_cases


def test_policy_boundary_100_variants():
    run = make_run("demo",demo_cases(),.2,1,"A")
    case = next(c for c in run["cases"] if c["base"] == 0)
    case.update(y=1,path="hidden",patient="protected",skin_tone="56",future={"value":1})
    visible = context(case,run,[SECOND])
    assert schema("runtime_context").is_valid(visible)
    assert not {"y","path","patient","skin_tone","future"} & visible.keys()
    valid = synthetic_decision(visible,SECOND)
    assert validate_decision(valid,visible)["action_id"] == SECOND
    assert validate_decision(synthetic_decision(visible,"stop"),visible)["action_id"] == "stop"
    for i in range(100):
        raw = json.loads(valid)
        mutation = i % 5
        if mutation == 0:
            raw["action_id"] = "stability_probe"
        elif mutation == 1:
            raw["evidence_ids"] = [f"future-{i}"]
        elif mutation == 2:
            raw["state_revision"] += i+1
        elif mutation == 3:
            raw["parameter_profile"] = "crop_v1"
        else:
            raw["y"] = 1
        with pytest.raises(ValueError):
            validate_decision(json.dumps(raw),visible)
    with pytest.raises(ValueError):
        validate_decision(valid.replace('{"action_id":','{"action_id":"stop","action_id":'),visible)


def test_provider_config_reads_inline_and_multiline_credentials(tmp_path):
    from skinguard.policy import local_profiles
    path = tmp_path / "provider"
    path.write_text(
        "模型名称：one\n端点地址：https://example.com/one\n模型编码：a\nAPI Key:\nfixture-one\n"
        "模型名称：two\n端点地址：https://example.com/two\n模型编码：b\nAPI Key: fixture-two\n",
        encoding="utf-8",
    )
    profiles = local_profiles(path)
    assert [p["key"] for p in profiles] == ["fixture-one","fixture-two"]
    assert [p["model"] for p in profiles] == ["a","b"]
