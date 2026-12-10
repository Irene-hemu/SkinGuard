"""Execute the pre-registered DDI image-level evaluation and publish aggregates."""
import argparse
import csv
from pathlib import Path

from skinguard.data import digest, load_json, write_json
from skinguard.phase2_ddi import inspect_ddi, load_truth, prepare_ddi, real_cases, real_tool, score_run
from skinguard.runtime import SECOND
from skinguard.store import Problem, encode

ROOT = Path(".runtime")
DATA = Path("../Data")
OUTPUT = Path("phase2/ddi")
GATE = Path("gates/phase2/G14/gate_report.json")
LOCK = Path("phase2/experiment_lock.json")
DEFAULT_POLICIES = ("B0", "B1", "B2", "B3", "B5", "C2", "C3", "Boundary")


def save_csv(path, rows):
    cols = list(dict.fromkeys(col for row in rows for col in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, cols)
        writer.writeheader()
        writer.writerows(rows)


def inventory(root, data, output):
    audit = inspect_ddi(data, model_root=root)
    write_json(output / "data_audit.json", audit)
    return audit


def _recipes(scope):
    if "recipes" in scope:
        raw = scope["recipes"]
        rows = [(str(name), float(k), float(b), int(seed)) for name, k, b, seed in raw]
    else:
        rows = [(name, .2, 1., 0) for name in DEFAULT_POLICIES if name != "Boundary"]
        rows.extend([("Boundary", .2, .5, 0), ("B1", .2, .5, 0), ("C2", .2, .5, 0),
                     ("B5", .2, .5, 0)])
    if not rows or len(set(rows)) != len(rows) or any(name not in DEFAULT_POLICIES for name, *_ in rows):
        raise Problem("DDI_RECIPE_INVALID", "DDI 仅接受锁定的已注册本地比较器")
    return rows


def _seal_all(root, lock_sha, cases, recipes):
    from skinguard.phase2 import run_policy

    directory = root / "ddi" / "sealed" / lock_sha
    identity = digest(encode([(c["id"], c["base"], c["p"]) for c in cases]).encode())
    sealed = []
    for recipe in recipes:
        name, ratio, budget, seed = recipe
        key = digest(encode(recipe).encode())[:20]
        target = directory / f"{key}.json"
        if target.exists():
            existing = load_json(target)
            run = existing["run"]
            expected = digest(encode({k: v for k, v in run.items() if k != "seal_hash"}).encode())
            if (existing["inputs"] != identity or existing["recipe"] != list(recipe)
                    or run["seal_hash"] != expected or not run["sealed"]):
                raise Problem("DDI_TRACE_HASH_MISMATCH", "DDI 封存轨迹或输入校验失败")
        else:
            run = run_policy(root, cases, name, ratio, budget, tool=real_tool, tools=(SECOND,), seed=seed)
            run.update(dataset="ddi", split="ddi_external", experiment_lock_sha256=lock_sha)
            run.pop("seal_hash")
            run["seal_hash"] = digest(encode(run).encode())
            write_json(target, {"recipe": recipe, "inputs": identity, "run": run})
        sealed.append((recipe, run))
        print(f"sealed {name} k={ratio} b={budget}", flush=True)
    return sealed


def _report(output, audit, prep, reports):
    baseline = next(row for row in reports if row["policy"] == "B1" and row["multiplier"] == 1)
    boundary = next(row for row in reports if row["policy"] == "Boundary")
    base_group = baseline["groups"]
    group_rows = []
    for key, group in boundary["groups"].items():
        original = base_group[key]
        group_rows.append(
            f"| {key} | {group['registered']} | {group['malignant']} | {original['initial_fn']} |"
            f" {group['captured_fn']} | {group['residual_fn']} | {group['review_count']} | {group['negative']} |"
        )
    text = [
        "# DDI 外部迁移与肤色分组核对",
        "",
        f"本次使用既有 PAD 编码器、分类头、风险头及阈值 {prep['base_threshold']:.6f}。DDI 共 "
        f"{audit['registered_images']} 张，{audit['malignant']} 张恶性，"
        f"{baseline['negative']} 张初始阴性，{baseline['initial_fn']} 张漏检。"
        f"基础预测未评分 {baseline['unscored']}，其中恶性 {baseline['unscored_malignant']}。",
        "",
        f"Boundary B={boundary['budget']}，K={boundary['review_count']}，额外捕获 "
        f"{boundary['captured_fn']}/{boundary['initial_fn']}。该列表的预算与排序在全队列分配。",
        "",
        "| 肤色 | 注册图像 | 恶性 | 原始漏检 | 捕获 | 剩余 | 额外复核 | 初始阴性 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *group_rows,
        "",
        "发布元数据无患者和病灶映射，使用图像级描述性计数，相关图像可能来自同一患者。"
        "历史接触使这批结果属于外部探索性验证。所有动作只用 PAD 固定头和在本机实际取得的第二模型观测。",
        "",
        "肤色与诊断只进入封存后的评估进程。DDI 只运行冻结的基础模型预处理及 DINO 第二模型，"
        "未运行额外图像扰动或 ROI。工具能力与 PAD 多工具配方不同，两种域的策略值应结合该限制解读。",
        "",
        "队列覆盖指基础疑恶中的真阳性与捕获的原始假阴性并集占恶性图像比例。"
        "实际复核纠错、临床结局与因果公平性没有测量。无事件组的比率留空。",
        "",
        "来源 DOI 10.71718/kqee-3z39。 [Stanford AIMI 数据说明](https://aimi.stanford.edu/datasets/ddi-diverse-dermatology-images)。",
    ]
    (output / "transfer_failure_analysis.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def run_external(root, data, output, lock_path, *, authorized):
    lock = load_json(lock_path)
    scope = lock["ddi"]
    if not authorized or scope.get("enabled") is not True:
        raise Problem("DDI_ACCESS_REQUIRED", "真实 DDI 审计需要已确认的研究授权与预注册")
    recipes = _recipes(scope)
    audit = inventory(root, data, output)
    if scope.get("metadata_sha256") != audit["metadata_sha256"]:
        raise Problem("DDI_LOCK_MISMATCH", "DDI 数据与预注册版本不同")
    prep = prepare_ddi(root, data, authorized=True, lock_path=lock_path,
                       progress=lambda completed, total: print(f"DDI base {completed}/{total}", flush=True))
    lock_sha = digest(lock_path.read_bytes())
    traces = _seal_all(root, lock_sha, real_cases(root, authorized=True), recipes)

    # Do not read the reference artifact until every prescribed trajectory has sealed.
    truth = load_truth(root, authorized=True)
    reports = [score_run(run, truth) for _, run in traces]
    omit = {"groups", "diagnoses", "group_gaps"}
    save_csv(output / "metrics.csv", [
        {key: value for key, value in report.items() if key not in omit} for report in reports
    ])
    for filename, field in (("group_metrics.csv", "groups"), ("diagnosis_metrics.csv", "diagnoses"),
                            ("group_gaps.csv", "group_gaps")):
        save_csv(output / filename, [
            {"policy": recipe[0], "ratio": recipe[1], "multiplier": recipe[2], "seed": recipe[3],
             "group" if field != "group_gaps" else "measure": group, **values}
            for recipe, report in zip(recipes, reports) for group, values in report[field].items()
        ])
    write_json(output / "run_manifest.json", {
        "interval_type": "descriptive_no_cluster_intervals", "experiment_lock_sha256": lock_sha,
        "analysis": "external_exploratory", "dataset": "DDI", "unit": "image",
        "remote_policy": False, "tools": [SECOND], "base_predictions": prep,
        "recipes": [{"strategy": r[0], "ratio": r[1], "multiplier": r[2], "seed": r[3],
                     "seal_sha256": run["seal_hash"]} for r, run in traces],
        "trace_private_path": ".runtime/ddi/sealed",
    })
    _report(output, audit, prep, reports)
    write_json(GATE, {
        "gate": "G14", "status": "pass", "analysis": "external_exploratory", "registered_images": audit["registered_images"],
        "recipe_count": len(traces), "experiment_lock_sha256": lock_sha, "inference": prep,
        "outputs": [str(output / filename) for filename in (
            "data_audit.json", "run_manifest.json", "metrics.csv", "group_metrics.csv",
            "diagnosis_metrics.csv", "group_gaps.csv", "transfer_failure_analysis.md")],
    })
    return prep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("inventory", "run"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--authorized-local-research", action="store_true")
    args = parser.parse_args()
    if args.operation == "inventory":
        result = inventory(args.root, args.data, args.output)
    else:
        result = run_external(args.root, args.data, args.output, args.lock,
                              authorized=args.authorized_local_research)
    print(encode(result))


if __name__ == "__main__":
    main()
