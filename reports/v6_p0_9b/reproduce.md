# 本地复算

在分支仓库根目录运行。按 [9B 环境说明](../v6_p0/reproduce.md) 准备同一批本机私有资产和冻结 9B 轨道，保留同级期末项目。新增本机快照为 Qwen/Qwen3.5-4B 的 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a。Python 环境、BF16、提示、图片预处理、校准和抽样均与 9B 一致。P0_MODEL=9b 与 4b 独立读写 .runtime/v6_p0_9b 和 .runtime/v6_p0_4b 及同名报告目录，不访问外部模型。A 沿用上一轮五档保护机制及 9B 五档冻结回执以固定历史参照。主实验 V、L 全量重新使用 9B，补充对照用 4B。B、C、D、F 对比均不使用 A 的意见。

```bash
umask 077
export HF_HUB_OFFLINE=1
bash scripts/replay_local.sh unittest discover -s tests -p test_v6_p0.py
for model in 9b 4b; do
    export P0_MODEL="$model"
    bash scripts/replay_local.sh scripts.v6_p0_prepare
    for file in inputs.json banks.json frozen.csv; do
        cmp ".runtime/v6_p0/$file" ".runtime/v6_p0_${model}/$file" || exit 1
    done
    bash scripts/v6_p0_collect.sh
    bash scripts/replay_local.sh scripts.v6_p0_stats
    bash scripts/replay_local.sh scripts.v6_p0_verify
    bash scripts/replay_local.sh scripts.v6_p0_zero
done
P0_MODEL=9b bash scripts/replay_local.sh scripts.v6_p0_verify --default
P0_MODEL=reference bash scripts/replay_local.sh scripts.v6_p0_zero
bash scripts/replay_local.sh scripts.v6_p0_zero_plot
bash scripts/replay_local.sh scripts.v6_p0_compare
sha256sum reports/v6_p0_{4b,9b}/*.{csv,png} .runtime/v6_p0_{4b,9b}/{predictions,trace,examples}.csv > .runtime/v6_p0_9b/checksums
for model in 9b 4b; do
    export P0_MODEL="$model"
    bash scripts/replay_local.sh scripts.v6_p0_stats
    bash scripts/replay_local.sh scripts.v6_p0_zero
done
bash scripts/replay_local.sh scripts.v6_p0_zero_plot
bash scripts/replay_local.sh scripts.v6_p0_compare
sha256sum -c .runtime/v6_p0_9b/checksums
```

采集脚本第一阶段先跑每折 4 张的冒烟并核验两方向，再用三卡并行，设备号可在脚本中调整。中断后再次调用同一脚本，会验证已完成的缓存键，跳过已计算的方向。若两套回执已齐，冷复算从 stats 开始。模型重新采集时运行时间与分批数值可能波动。

零权重消融从首批 V 的两个方向 logit 单独拟合每折校准器。在读取双模型结果之前构建仅有 B、Q、V、肤色偏移的输入。固定 V∈{0,10,15,20}%，L 的 15 个百分点全部归还 B。核对 651 张的初评概率、判类、是否进入 P1/P2 及最终分数。零分支预测容差 1e-14，路径要求完全一致。统计差为零文字组减 15% 文字组。extra=True 启用跨界，False 仅按灰区。end_ 列只统计两组都自动处理的同一批病例。单组原始数据、匿名例子和模型回执只保存在本机。
