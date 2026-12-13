"""Execute at most five explicitly requested synthetic university API checks."""

import argparse
import json
from collections import Counter
from pathlib import Path

from skinguard.data import write_json
from skinguard.phase2_provider import DEFAULT_PROFILES, MAX_COMPLETION_TOKENS, LivePolicy, chat_url
from skinguard.policy import local_profiles
from skinguard.runtime import SECOND, STABILITY


PROJECT = Path(__file__).resolve().parents[1]
SMOKE_SCOPE = "phase2-g11-synthetic-smoke-v1"
SMOKE_CAP = 5


def fixtures():
    for i, (profile, score, risk, budget) in enumerate([
        (0, .46, .48, 1), (1, .48, .44, 3), (0, .22, .27, 3),
        (1, .38, .45, 1), (0, .37, .42, 4),
    ]):
        run = {"id": "phase2-synthetic-smoke-v1", "mode": "demo", "dataset": "synthetic",
               "revision": i, "attempts": 0, "budget": budget, "spent": 0}
        case = {"id": f"synthetic-{i}", "base": 0, "p": score, "risk": risk,
                "quality": {"blur": 20, "over": .02, "under": .03, "aspect": 1.25},
                "excluded": [], "observations": {}}
        yield profile, case, run, [SECOND, STABILITY]


def execute(root, out, gates, config_path):
    policies = {
        i: LivePolicy(root, SMOKE_SCOPE, profile_index=i, request_cap=SMOKE_CAP, authorized=True,
                      synthetic=True, config_path=config_path)
        for i in (0, 1)
    }
    diagnostics = Counter()
    blocked = Counter()
    for profile, case, run, candidates in fixtures():
        _, receipt = policies[profile].choose(case, run, candidates)
        if receipt["status"] != "ok":
            diagnostics[receipt["code"]] += 1
            if receipt["status"] == "blocked":
                blocked[receipt["code"]] += 1
            if diagnostics[receipt["code"]] >= 2:
                break  # Stop on the second matching failure; never replay a failed network call.

    receipts = policies[0].receipts()
    validations = sum(receipt["status"] == "ok" for receipt in receipts)
    observed = sorted({receipt["model_actual"] for receipt in receipts if receipt.get("model_actual")})
    transport_failures = [receipt["code"] for receipt in receipts if receipt.get("http_status") is None]
    configured = []
    for i, profile in enumerate(local_profiles(config_path)):
        try:
            approved_route = bool(chat_url(profile.get("url", "")))
        except ValueError:
            approved_route = False
        configured.append({
            "index": i, "approved_route": approved_route,
            "credential_present": bool(profile.get("key")),
            "model_id_present": bool(profile.get("model")),
        })

    out.mkdir(parents=True, exist_ok=True)
    with (out / "smoke_receipts.jsonl").open("w", encoding="utf-8") as handle:
        for receipt in receipts:
            handle.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")
    write_json(out / "policy_manifest.json", {
        "provider": "shanghaitech_genai",
        "transport": "direct_https_openai_chat_completions",
        "official_guide": (
            "https://aiplat.shanghaitech.edu.cn/_upload/article/files/9e/52/"
            "e8e9d4574a4386cb0ccf1614b548/fe158a03-d45e-41db-a895-d3400cf328bf.pdf"
        ),
        "configuration": configured,
        "synthetic_smoke_request_cap": SMOKE_CAP,
        "completion_token_cap_per_request": MAX_COMPLETION_TOKENS,
        "prompt_sha256": policies[0].prompt_hash,
        "schema_sha256": policies[0].schema_hash,
        "eligible_case_scope": "synthetic smoke; separately authorized PAD numeric summaries in later runs",
        "case_tokens": "new random case, run and observation tokens in each network request",
        "rounding_decimals": 2,
        "network_retries": 0,
        "provider_models_observed": observed,
        "receipt_contains_raw_content": False,
    })
    gate = {
        "status": "partial" if validations else "blocked",
        "synthetic_attempts": len(receipts),
        "synthetic_http_responses": sum(r.get("http_status") is not None for r in receipts),
        "synthetic_validated_decisions": validations,
        "synthetic_requested_5": preparations_met(receipts, validations),
        "real_pad_decisions": 0,
        "provider_model_verified": bool(observed),
        "repeated_failure_stop_used": any(n >= 2 for n in diagnostics.values()),
        "failure_codes": dict(Counter(r["code"] for r in receipts if r["status"] != "ok") + blocked),
        "transport_failures": transport_failures,
        "pricing": "unknown",
        "receipt_path": "phase2/llm/smoke_receipts.jsonl",
        "remaining_gate": "20 legal actual authorized PAD numeric decisions and real local tool linkage",
    }
    write_json(gates / "gate_report.json", gate)
    (out / "api_diagnostics.md").write_text(
        "# 校内接口验收\n\n"
        f"配置来源发现 {len(configured)} 项。本轮仅发合成状态，请求账本保留 {len(receipts)} 次"
        f"预留，收到 {gate['synthetic_http_responses']} 次 HTTP 响应，"
        f"严格 schema 验证通过 {validations} 次。计划上限为 {SMOKE_CAP}。\n\n"
        f"失败代码汇总 {json.dumps(gate['failure_codes'], ensure_ascii=False)}。\n\n"
        "直连校园 HTTPS，按照官方 OpenAI 兼容指南从配置基址附加 chat/completions。"
        "关闭环境代理和跳转。每次预留在发送前写入 SQLite，未完成响应仍占预算，"
        "相同输入重放前一回执。用量与费用缺失时记录为空。未记录响应全文或凭证。\n\n"
        "合成 smoke 验证仅覆盖真实接口和结构校验。真实 PAD 决策计数、工具执行和 H2 "
        "由后续独立授权阶段另记。\n",
        encoding="utf-8",
    )
    return gate


def preparations_met(receipts, validations):
    return len(receipts) == SMOKE_CAP and validations == SMOKE_CAP


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-live-synthetic-smoke", action="store_true", required=True)
    parser.add_argument("--root", type=Path, default=PROJECT / ".runtime")
    parser.add_argument("--out", type=Path, default=PROJECT / "phase2/llm")
    parser.add_argument("--gate", type=Path, default=PROJECT / "gates/phase2/G11")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_PROFILES)
    args = parser.parse_args()
    gate = execute(args.root, args.out, args.gate, args.config_path)
    print(json.dumps(gate, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
