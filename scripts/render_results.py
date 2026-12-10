"""Render public result figures and populate the course report from frozen results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
FIGURES = ROOT / "figures"


def main():
    payload = json.loads((RESULT / "primary_results.json").read_text(encoding="utf-8"))
    metrics = payload["primary"]
    with (RESULT / "budget_metrics.csv").open(newline="",encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    FIGURES.mkdir(exist_ok=True)
    policies = ["B0","B1","B2","B3","B4","B5","REF"]
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    ax.bar(policies,[metrics[p]["captured_fn"] for p in policies],
           color=["#7a8290","#4566a7","#557cad","#6499be","#86aeb7","#218675","#9178aa"])
    ax.set(title="PAD internal test · primary operating point",ylabel="Captured baseline false negatives")
    ax.set_ylim(bottom=0)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIGURES / "primary_capture.png",dpi=145)
    plt.close(fig)

    parameters = ([0.,.5,1.,2.],[.1,.2,.3])
    fig,axes = plt.subplots(1,3,figsize=(10,3.6),layout="constrained",sharey=True)
    for ax,policy in zip(axes,("B1","B3","B5")):
        table = {(float(r["ratio"]),float(r["multiplier"])):float(r["capture"]) if r["capture"] else np.nan
                 for r in rows if r["policy"]==policy and not r["ablation"]}
        values = [[table[k,b] for b in parameters[0]] for k in parameters[1]]
        image = ax.imshow(values,vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
        ax.set(xticks=range(4),xticklabels=parameters[0],yticks=range(3),yticklabels=parameters[1],
               title=policy,xlabel="B per negative")
        for i,row in enumerate(values):
            for j,value in enumerate(row):
                if np.isfinite(value):
                    ax.text(j,i,f"{value:.0%}",ha="center",va="center",
                            color="white" if value > .6 else "#18283d")
    axes[0].set_ylabel("K ratio")
    fig.colorbar(image,ax=axes,label="Baseline FN capture")
    fig.savefig(FIGURES / "budget_capture.png",dpi=145)
    plt.close(fig)
    groups=metrics["B5"]["groups"]
    with (RESULT/"group_primary.csv").open("w",newline="",encoding="utf-8") as handle:
        fields=["policy","group","registered","negative","malignant","initial_fn","review_count",
                "captured_fn","residual_fn","residual_scored","review_rate","small_events"]
        writer=csv.DictWriter(handle,fields,extrasaction="ignore")
        writer.writeheader()
        for policy in policies:
            for group,data in metrics[policy]["groups"].items():
                writer.writerow({"policy":policy,"group":group,**data})
    baseline=metrics["B1"]; learned=metrics["B5"]
    table="\n".join(f'| {policy} | {metrics[policy]["captured_fn"]} | {metrics[policy]["residual_fn"]} | '
                   f'{metrics[policy]["spent"]} | {metrics[policy]["tool_failures"]} |' for policy in policies)
    def ci(policy):
        bounds=payload["paired"].get(policy,{}).get("capture_delta_ci95")
        return "无法估计" if not bounds else f"{bounds[0]:+.1%} 至 {bounds[1]:+.1%}"
    report = f"""# SkinGuard 课程报告

## 问题与方法

本地研究原型面向皮肤病图像模型验证。在冻结基础恶性分类之后，系统先将基础疑恶和无法自动评估病例单列，再用 B 次额外逐图推理和 K 个额外名额审计初始阴性。工具证据经按已观测掩码训练的风险头更新额外复核排序。固定规则和学习策略使用相同的病例调度、工具和约束。人工操作保留独立分支；检索只支持一般知识说明。

## 实验

PAD-UFES-20 的 2,298 张图像来自 1,373 名患者。患者与病灶编号组合生成 1,891 个注册病例。患者、共享病灶编号和确认/可能重复的图像在划分中同组。EfficientNet-B0 和 DINOv2-S 冻结编码器，使用训练子集拟合 L2 Logistic 头，校准子集估计温度及冻结基础分类阈值。风险子集的分组交叉拟合构造动作收益。在开发验证中固定 B5 为 H1 候选，后续测试真值从封存输出独立评估。协议见 results/experiment_lock.json。

## 主要结果

内部测试 {baseline["registered"]} 例，恶性 {baseline["malignant"]} 例，基础疑恶 {baseline["base_positive"]} 例，无法自动评估 {baseline["unscored"]} 例，初始阴性 {baseline["negative"]} 例。原始假阴性 {baseline["initial_fn"]} 例。主点 K={baseline["review_count"]}，B={baseline["budget"]}。

| 策略 | 捕获原始 FN | 剩余 FN | 额外逻辑前向 | 工具失败 |
|---|---:|---:|---:|---:|
{table}

B5 较 B1 的 FN 捕获率差的患者组件配对条件 95% 区间为 {ci("B1")}，较 B2 为 {ci("B2")}。H1 状态为**{payload["interpretation"]["H1"]}**。区间基于同一批已冻结的风险分数和观察，未涵盖重新训练、重新分配 B 或 LLM 变异。H2 暂无真实校内 API 实验。REF 有独立的全工具成本。

![主点捕获](figures/primary_capture.png)

![预算敏感性](figures/budget_capture.png)

## 失败与限制

- 开发验证只观察到少量原始假阴性。肤色分组的有效事件更少，使用原始计数做描述性审计。分组负担和剩余 FN 分母见 results/group_primary.csv。
- 稳定性探针在 riskfit 交叉拟合时未改善纯基础与质量风险头的 Brier 分数，说明固定扰动对本批数据的补充价值有限。
- 历史接触和预训练重叠未知。数据仅来自 PAD，DDI 未启用。测试中的复核捕获是进入人工队列的观测指标，缺少医生结果。
- 相同的视觉逻辑预算与缓存复用可以对齐查询上限。工具物理前向、耗时及缓存分别记录在 results/budget_metrics.csv。

## 贡献

实际分工和排序待成员确认。证据见 contribution.md、本地 Git 历史和各阶段验收报告。AI 使用和纠错见 ai-usage.md。
"""
    (ROOT/"report.md").write_text(report,encoding="utf-8")


if __name__ == "__main__":
    main()
