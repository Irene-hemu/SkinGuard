# 运行清单与复核记录

[中文架构复盘](../story.md) · [协议](../../../docs/architecture_replay.md) · [冻结参数及哈希](manifest.json) · [配对图](brief.png) · [完整配对图与随机分布](paired.png)

2026-12-17 上海时间。独立分支 experiment/architecture-replay。DMY 起点 b9b4ca5，病例运行代码 20d95b5。原版脚本、留档表和 DMY 分支未修改。预检中的 AUROC 差异、计算环境选择、提示和接口格式变化见[预检记录](../../../docs/replay_preflight.md)及协议末尾修订。

## 数据与冻结条件

DDI 排除 291、292、293、297、546 后按 ID 升序，651 例含 166 例恶性。恶性与原始肤色联合分层五折，种子 42。历史阈值 0.294068032640493，严格小于阈值，五折分别 104、88、99、89、84 例。第四次重建按原算法得到 0.29405481681589446，与历史池逐例一致。主终点排名使用历史池，优先高分，同分 ID 升序。拟合使用对应训练折，训练特征来自内折预测。E 和各工具子集沿用标准化逻辑回归，不复用 PAD 分类头。

用 84% 中心裁剪、最长边 512 的目标图和 4 张最长边 384 的训练折参考图，依次为恶性、良性、恶性、良性。原图和 JPEG 哈希、训练折归属、参考顺序及目标位置均已核验。参考标签、诊断和肤色来自训练折。目标 ID、路径及疾病不进消息。对照共用同一五图前缀。请求顺序按固定种子和原图哈希打乱。连续分为正向 A 减 B 和反向 B 减 A 两个首 token 对数概率差的均值。硬投票只看同一响应的首 token。未观察到候选缺失，反向有 3 次首 token 为其他字符，其中 2 次触发原版弃权标记。硬票记 0.5，连续分按原实现保留，未删除病例。

## 账本与资源

- 学校 Qwen-3.8，响应标识均为 qwen-instruct，无法验证后端的精确权重版本。所有外联经 127.0.0.1 的 27898 端口。本次未切换供应商。用户已确认处理许可与免费额度。
- 第一次真实预检因整数格式失败中止，29 次成功 HTTP 响应共 56,744 token 另计。提示未改，增加原生整数输出约束后重跑全部四路。入选版本每折 4 例共 20 例，80 次有效请求共 156,455 token，双候选可读、无弃权且完整的病例 20/20。试跑已计入正式账本。
- 正式账本覆盖 2,604 次有效视觉调用、49 次调度及 1 次动作修复，另有 31 次 HTTP 429，合计 2,685 次请求，成功响应报告 5,158,034 token。免费，失败响应未报告的 token 不推算。首末请求相隔约 122 分钟。试跑后限速 2.08 秒，传输钩子等待计入 [cost.csv](cost.csv) 的 seconds，429 后额外退避不计入该列。合成和网关诊断不计入正式成本，早期手工探针未完整记录用量。
- 调度每折实际检查数与上限完全相同，合计 232 次。无需追加提前停止的配平实验。缓存命中不重复计费。模型调用与预计算工具的逻辑检查单独列示。表中 checks 只表示调度场景的额外检查，其他行 0 不代表推理免费或没有计算量。后续融合无新增调用。
- B1 单向复用 B+，双向整数和 B2、B2E 共用 B+ 与 B−。C1single 复用 C+，硬票、C1、D1、D2、C2E 共用 C+ 与 C−。每个方向均为 651 次成功响应。[flags.csv](flags.csv) 单列非 A/B、弃权及截断。各组重叠调用不能相加。

## 统计口径

[metrics.csv](metrics.csv) 中 A 系列的 AUROC、AUPRC 和 Brier 只在 464 例上计算，其他组为 651 例。AUPRC 采用 average precision。Brier 在各自评估范围内按同一五折做一维 Platt 校准，排名用原分，避免校准改变席位。distinct 到 hits_max 各列均在阴性池计算。tied 是边界整个同分组大小，seats 是该组入选席位，均为 1 表示边界唯一。100 套确定性哈希同分次序只检验排序敏感性。

[paired.csv](paired.csv) 以左减右，按病例重采样 2,000 次，重排前 93，取 2.5% 和 97.5% 分位数。组间共享抽样。置信区间仅描述固定预测下的抽样波动，不含训练、提示、推理及调度不确定性，未校正多重比较。[tone.csv](tone.csv) 使用实际肤色和全局名额，按组列示。D2 使用训练折拟合的肤色估计器，估计结果与历史相差 1 例。

## 如何复核

在已准备好独立环境的工作树根执行。以下命令不发送病例。verify 只接受已存在的请求缓存，用拒绝网络的模拟传输重建消息、解析、调度和全部分数，并以独立的 DataFrame 排序逐组核对席位命中数。

```bash
scripts/replay_local.sh pytest -q tests/test_replay.py
scripts/replay_local.sh skinguard.replay.stats
scripts/replay_local.sh skinguard.replay.report offline
scripts/replay_local.sh skinguard.replay.report formal
scripts/replay_local.sh skinguard.replay.figure
scripts/replay_local.sh skinguard.replay.verify
```

已执行 10 项测试，涵盖泄漏、同分、动作、限流、缓存、版本漂移、输入顺序、读出方向、配对、试跑门槛、全流程模拟与整数格式。真实账本已通过离线重放，所有请求键命中，调度、分数、配对病例及每组命中一致。原版留档的 D1 与 D2 使用原始 N 和 C1 重拟合，最大误差均为 8.89×10⁻¹⁶ 以内。

## 从原图重新运行

使用干净的独立工作树，勿覆盖已封存的 .runtime/replay/v1。隐私原因不提供病例、逐例预测、权重、请求体、私有缓存和密钥。数据位于相邻的 ../Data/ddi_data，旧资产从 ../project/.runtime 的 weights 与 phase3/monet 只读加载。正式外发只在相同数据处理许可与预算有效时执行。独立 API 配置由本地 ../api/api 读取。

1. Python 3.10.19 的 .runtime/env 使用 requirements.lock 的核心数值依赖，另装 pandas 2.3.3、scikit-image 0.24.0。.runtime/monet-deps 使用 transformers 4.53.3、tokenizers 0.21.2、safetensors 0.5.3、huggingface-hub 0.33.5。第四次 DMY 重建独用 .runtime/torch211 覆盖 torch 2.11.0+cu130、torchvision 0.26.0 与 cuDNN 9.19。DINO 使用 torch 2.5.1+cu124、torchvision 0.20.1。MONET 在 CPU 上提取。绘制中文图使用系统 Noto Sans CJK。
2. 外联下载使用显式代理。两个官方权重取自 download.pytorch.org/models 下的 resnet50-11ad3fa6.pth 和 vit_b_16-c867db91.pth，存于 .runtime/hub/checkpoints。base 校验 SHA256，旧工具加载器校验 DINO 版本和 MONET 模型文件。不要跨数值环境复用旧 embedding 缓存。
3. 以下 GPU 号是本次使用的设备，复跑前确认空闲。当前发布版保留了已批准的 AUROC 偏差记录规则和正式时的限速脚本。正式入口核验冻结清单，数值环境、版本或输入不符时停止。运行中保持 Git 版本不变。首次生成报告后只需本地复核，切换提交后不要以新版本复用旧调用。

```bash
scripts/replay_local.sh skinguard.replay.base
REPLAY_TORCH211=1 CUDA_VISIBLE_DEVICES=6 scripts/replay_local.sh skinguard.replay.numeric
CUDA_VISIBLE_DEVICES=6 scripts/replay_local.sh skinguard.replay.tools dino
scripts/replay_local.sh skinguard.replay.tools monet
scripts/replay_local.sh skinguard.replay.tools fit
scripts/replay_local.sh skinguard.replay.fusion
scripts/replay_local.sh skinguard.replay.references
scripts/replay_local.sh skinguard.replay.trials
scripts/replay_local.sh skinguard.replay.local
scripts/replay_local.sh skinguard.replay.readout
scripts/replay_local.sh skinguard.replay.run check
scripts/replay_local.sh skinguard.replay.run pilot
scripts/replay_local.sh skinguard.replay.pace full
```

缓存只保存在本机。可凭公开汇总复查组间差值，精确重放依赖授权的本地数据和私有响应账本。后端即使温度为 0 也不保证未来返回相同结果。
