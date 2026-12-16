# 架构复现实验预检记录

2026-12-17，独立工作树，基线 b9b4ca5。本文只记录诊断，正式病例实验尚未启动。

## 哪一步未通过

复算历史 CSV 的 ResRaw、N、C1、D1、D2 五组结果均与协议一致。以 CSV 中的 N 和 C1 重做第二层拟合，D1、D2 的逐例最大绝对误差均小于 1e-15。原图重建存在偏差。

| 原图重建环境 | Raw AUROC | N AUROC | Raw 挽回 | N 挽回 | 阴性池对称差 | 与第四次的参考序列差异 |
|---|---:|---:|---:|---:|---:|---:|
| 历史 CSV | 0.7376 | 0.7558 | 25 | 28 | 0 | 未存档 |
| torch 2.5.1，cuDNN 9.1，TF32 | 0.7379 | 0.7558 | 25 | 28 | 1 | 2 |
| 同上，关闭 TF32 | 0.7378 | 0.7558 | 25 | 28 | 2 | 6 |
| torch 2.5.1，cuDNN 9.10.2，TF32 | 0.7379 | 0.7558 | 24 | 28 | 1 | 3 |
| torch 2.11，cuDNN 9.19，TF32 | 0.7379 | 0.7559 | 25 | 28 | 0 | 0 |

所有挽回数均用历史池前 93 席计算。对称差由每个环境重新执行原版特异度阈值算法后与历史池比较。第四次自动阈值 0.29405481681589446，历史阈值 0.294068032640493。两套各自的阈值生成完全一致的池。第四次 Raw、N 最大逐例概率误差约 0.004895、0.002170。四次 ViT Raw 特征逐元素相同。计算环境确实影响 ResNet50，仍缺历史设备、卷积内核和原始 embedding 缓存，无法唯一归因。第四次是首个同池的诊断环境，四位 AUROC 门槛仍未满足。未改阈值、折或病例。

## 已完成的本地工作

新环境采用 Python 3.10.19，独立 venv。基础包按 requirements.lock 中的 torch、torchvision、NumPy、Pillow、scikit-learn 版本，另用 pandas 2.3.3、httpx 0.28.1、matplotlib 3.7.0。MONET 按旧版哈希检查模型文件，独立加载 transformers 4.53.3。DINOv2 采用旧版仓库固定提交和权重，使用归一化 CLS 特征。两者均不加载旧分类头。第四次仅在重建 DMY 图像特征时切换 torch 2.11.0+cu130 和 torchvision 0.26.0，头部拟合仍使用相同版本 scikit-learn。

- 651 张图通过原图、目标及参考编码哈希去重，病例级分层。没有患者标识支持患者级独立性声明。
- 按各折第 ceil(0.2n) 大概率确定边界，以概率绝对距离排序，同距离按 seed 42 加折号生成的匿名序号。A1 各种子分别初始化随机数流，跨折顺序使用。A2 依 V、D、M 顺序执行。首轮之后只公开各槽位当前已取得的信息。
- 候选第四套环境的本地诊断中，初筛挽回 25，单加 V、D、M 分别为 27、34、24，全开 31。A2 为 32，随机策略 30 种子中位数 29，范围 26 至 31。工具全开和单加的成本与调度不同。不能据此更改工具次序或预测 A3 结果。
- 历史 C1 相对 N 独有 15，共同 11，N 独有 17。差值 −2，病例配对重排 bootstrap 区间 [−11, 8]。仅作统计代码校验。

## 调用状态

用户已确认学校接口处理范围、免费不限量，仍可能限流。仅使用学校网关及本机 27898 代理。合成色块第一次得到解释文字，严格整数校验拒收。将整数指令移动到末尾后，合成调用一次超时、两次 HTTP 500，独立纯文本探针同为 500。保留失败记录，未发送病例。恢复后须重新验证合成输入、冻结版本，再检查正式门槛。

## 本地复核

在实验工作树执行。运行产物均位于忽略目录，跨环境必须隔离 embedding 缓存。四次原始运行分别保存在 .runtime/replay/v1 下的 tf32、fp32、cudnn910 子目录及 v1 本身。

```bash
scripts/replay_local.sh pytest -q tests/test_replay.py
scripts/replay_local.sh skinguard.replay.base
scripts/replay_local.sh skinguard.replay.stats
# 在已有第四次重建文件时检查检索、工具和调度
scripts/replay_local.sh skinguard.replay.references
scripts/replay_local.sh skinguard.replay.tools fit
scripts/replay_local.sh skinguard.replay.local
scripts/replay_local.sh skinguard.replay.trials
```

## 更新

用户已批准记录 AUROC 偏差后继续。按协议 v1.1 冻结第四次重建，其他三次仅作诊断。全部 651 例目标图与参考图的四路消息前缀已在本地逐项核验。重新计算的估计肤色有 1 例变化，不影响 contrastive_2m2b 检索。学校网关最小纯文本检查返回 HTTP 500，错误信息为“服务暂时不可用，请稍后重试”。

## 最终状态

学校接口后续恢复，协议 v1.2 试跑通过，已完成 651 例四路读出、调度和融合。前文为按时间保存的预检快照。[正式报告](../reports/replay/story.md)和[运行记录](../reports/replay/formal/README.md)包含最终结果和复核步骤。
