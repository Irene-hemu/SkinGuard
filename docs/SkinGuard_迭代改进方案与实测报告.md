# SkinGuard 迭代改进方案与 DDI 多模态实测报告

## 1. 问题定位：为什么早期接入 LLM 会拉低指标

SkinGuard 需要在初筛视觉模型给出阴性判断或不确定风险后，利用有限复核名额把高风险漏诊病例推入人工复核队列。结合 PAD-UFES-20（Phase 7–9）与 DDI 外部测试集（Phase 10 Round 1）的实测复盘，早期直接引入语言模型导致指标下降的原因有四点：

1. **纯文本离散打分产生大量同分，排序退化**：Phase 7 独立工具代理 `A4` 将 590 例初始阴性中的 541 例打出 20 分，捕获率仅 19/81（23.46%，AUROC 0.5377），明显低于双编码器冻结基线 `S04`（44/81，54.32%，AUROC 0.7898）。Phase 8 的无图文本协议 `T0`/`T1` 仍有 504–580 例扎堆单一分值。在 DDI 90 例盲测的同批对照中，`LLM_Old_Discrete`（只给数值概率、输出 0–100 整数）只产生 53 个不同分值，最大同分 5 例，AUROC 为 0.7398，低于仅用视觉编码器的 `ViT_Raw_P0`（0.7618）。
2. **Round 1 过拟合与测试集拟合噪声**：Round 1 在 `fit_vision_head` 中正则化网格最细只设到 `C=0.01`，在 561 例训练池上偏欠正则；同时直接在 90 例测试集上做 5 折交叉拟合 4 维逻辑回归融合头，每折训练仅 72 例（恶性约 18 例），引入了小样本拟合方差。
3. **通用零样本 VLM 在深肤色组（`FST V–VI`）判别失效**：DDI 中 `56` 组 207 张图有 119 张为带透明通道的 RGBA（占比 57.5%），直接转 RGB 易受黑底混杂影响；即使合成纯白底后，通用模型 `Qwen-3.8` 零样本看图（`VLM_ZeroShot_Crop`）在 90 例上总体 AUROC 只有 0.6639，在 `FST 56` 组更跌至 0.3789（`Sens@Spec80` 仅 0.1429，7 例恶性仅检出 1 例）。统计 DDI 干净数据集中 `FST 56` 的 48 例恶性病理分布可知，其中 `mycosis-fungoides` 占 26 例（54.2%），另有肢端/原位黑素瘤 6 例，而深色良性脂溢性角化病、蓝痣和寻常疣容易在无参照时被通用模型误判。
4. **周缘启发式肤色估算抗噪能力差**：基于 CIE Lab `ITA°` 剔除中心 `[0.25, 0.75]` 框和边缘的 `auto_ITA` 算法虽然在 651 例上零不可靠样本，但相对真实 `skin_tone` 的准确率全集只有 43.47%（Macro-F1 0.4143），测试集也只有 50.00%（Macro-F1 0.4810）。病灶周缘阴影和红斑会系统性压低 `L*` 并抬高 `b*`，将大量 `12`/`34` 误判为 `56`。

---

## 2. Phase 10 Round 2 结构性改进（零测试集泄漏）

针对上述四项定位，Round 2 在 `src/skinguard/vlm_audit.py` 与 `scripts/phase10_ddi_benchmark.py` 中重构了完整流水线。所有特征筛选、融合参数拟合、软门控搜索、肤色估计器训练与群体校准均严格隔离在 `train_561` 及其子集 `cal-45` 内，测试集（`test-90`）的标签与真实 `skin_tone` 零参与。

### 2.1 数据清理与纯训练集堆叠基座
- **去重与分层划分**：从只读 `ddi_metadata.csv`（656 行）剔除已确认重复与肤色冲突的 5 条记录（`DDI_ID`: 291, 292, 293, 297, 546）得 651 例。按 `SEED=42` 分层抽出 **90 例盲测集**（`12`: 7 恶 23 良；`34`: 9 恶 21 良；`56`: 7 恶 23 良），其余 **561 例**作训练与检索池；再从 561 例中按 `SEED=42` 分层抽出 **45 例校准集 `cal-45`**（`12`/`34`/`56` 各 5 恶 10 良）。
- **宽正则网格与纯 `train_561` 堆叠**：将 `fit_vision_head` 网格下延至 `(0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 1.0)`。561 例 5 折交叉验证选出最优正则化系数为 `ResRaw=0.001`、`ViTRaw=0.002`、`ResTTA=0.001`、`ViTTTA=0.002`，用这 4 路 OOF logits 在 `train_561` 上堆叠拟合 `Numeric_Stack`（最优 `C=1.0`）。同时构建离线余弦核加权 `kNN(k=4)` 对照 `Numeric_Stack_kNN`（`train_561` 留一法与 `Numeric_Stack` 4 路特征联合拟合，最优 `C=0.5`），用于剥离纯检索与 VLM 看图推理的各自贡献。

### 2.2 对比式多模态病例检索（`VLM_CaseRAG`）与工具能力画像
- 在独立校准子集 `cal-45` 上，对比了三种从 `train_561` 检索 4 张参考图的方案（查询图裁剪 `[0.08, 0.08, 0.92, 0.92]` 缩至 512px，参考图缩至 384px JPEG 90，附上训练集活检标签、病种与肤色，并强制断言排除查询病例自身）：

| `cal-45` 检索模式 | `VLM_CaseRAG` AUROC（总 / 12 / 34 / 56） | `Fusion_Cal45_LogReg_OOF` AUROC | `Fusion_Cal45_StdBlend_OOF` AUROC | `LogReg` LogLoss | `ab_swap_corr` | `abstain_rate` |
|---|---|---|---|---:|---:|---:|
| `top4`（最近邻 4 张） | 0.7156 / 0.6600 / 0.7600 / 0.7200 | 0.7356 | 0.7444 | 0.5495 | 0.8651 | 0.0000 |
| `same_tone_2plus2` | 0.7456 / 0.6800 / 0.8700 / 0.6800 | 0.7911 | 0.7889 | 0.5060 | 0.7795 | 0.0222 |
| `contrastive_2m2b`（2 恶 + 2 良交替） | **0.7822** / 0.6200 / **0.9800** / **0.7800** | **0.8222** | **0.8267** | **0.4633** | 0.8036 | 0.0000 |

- `top4` 会因近邻全为良性导致 `12` 组下滑，而 `contrastive_2m2b` 在 `cal-45` 上让 `VLM_CaseRAG` 单独超越 `Numeric_Stack`（0.7556）与 `Numeric_Stack_kNN`（0.7533），融合后 LogLoss 降至 0.4633 且两路系数均为正（`[0.8876, 1.074]`）。据此锁定 `contrastive_2m2b` 用于 `test-90`，所有 `VLM_CaseRAG` 分数通过 A/B 互换双向 `top_logprobs` 计算连续差值。
- **离线工具能力画像（`tool_capability_profile`）**：严格只在 `train_561` OOF 与 `cal-45` 上统计各工具分肤色 AUROC，为软门控与 Top-18 复核摘要提供先验依据：
  - `train_561` OOF AUROC（总 / 12 / 34 / 56）：`ResNet50_Raw_P0` `0.7379`（0.7214 / 0.7763 / 0.7364）、`ViT_Raw_P0` `0.7217`（0.7320 / 0.7575 / 0.7102）、`ResNet50_TTA_Bal` `0.7540`（0.7243 / 0.7959 / 0.7566）、`ViT_TTA_Bal` `0.7331`（0.7281 / 0.7653 / 0.7450）、`Numeric_Stack` `0.7577`（0.7212 / 0.8015 / 0.7783）。
  - `cal-45` AUROC（总 / 12 / 34 / 56）：`VLM_ZeroShot_Crop` `0.6467`（0.8800 / 0.8000 / 0.3000）、`VLM_CaseRAG` `0.7822`（0.6200 / 0.9800 / 0.7800）。

### 2.3 连续软门控（`SoftGate_pDark`）、`FairCal` 与选择性路由
- **无泄漏肤色估计**：在 `train_561` 上用 `[norm(vit_tta), norm(resnet_tta), ita_deg/50.0]` 训练 `VisionSkinToneEstimator`（5 折 OOF Macro-F1 = 0.6639，最优 `C=0.005`）。在 `cal-45` 上，`VisionSkinToneEstimator` 准确率达 **0.7556**（Macro-F1 **0.7597**），高于同池对比的 3 锚点多图法 `VLM_SkinTone_Anchored`（准确率 0.5778，Macro-F1 0.5872）与二者集成（准确率 0.6889，Macro-F1 0.6891），故关闭 `--use-vlm-skintone`，零额外 VLM 肤色 API 开销。
- **`SoftGate_pDark` 连续单调软门控**：用 `VisionSkinToneEstimator` 输出的连续深肤色概率 `p_dark = P(FST 56 | image)` 替代生硬的离散切换，定义 `alpha = clip(a0 + gamma * p_dark, 0.05, 0.90)`，融合得分 `s_raw = (1 - alpha) * z_num + alpha * z_vlm` 外接 1D 逻辑回归。仅在 `cal-45` 5 折分层 OOF 上网格搜索锁定 `a0 = 0.50`、`gamma = 0.45`，将 `cal-45` OOF LogLoss 从固定融合的 `0.4633` 降至 **`0.4558`**，`cal-45` OOF AUROC 升至 **`0.8289`**（`12` 组由固定融合的 `0.6600` 提至 `0.7200`，`34` 组 `0.9600`，`56` 组 `0.7600`）。在 `test-90` 上实际分布分位数为 `[0.5004, 0.5134, 0.5567, 0.7779, 0.9000]`。
- **经验贝叶斯收缩 `FairCal`**：严格按预测肤色 `est_skin_tone` 分组减去良性 80% 分位数偏移。`Numeric_Stack_FairCal` 直接使用 `train_561` 偏移（`12`: +0.0689, `34`: -0.3588, `56`: +0.3275）；`Fusion_Num_VLM_FairCal` 结合 `train_561` 先验与收缩后的 `cal-45` VLM 偏移合成 `eb_deltas`（`12`: **+0.1123**, `34`: **-0.2913**, `56`: **+0.0549**）；`Fusion_SoftGate_pDark_FairCal` 先在 `train_561` 按 `est_skin_tone` 算出组均权重 `alpha_g`（`12`: 0.5297, `34`: 0.5615, `56`: 0.8488），再按 `(1 - alpha_g)/sd_num * delta_num + alpha_g/sd_vlm * shrink * delta_rag` 乘校准斜率得到 `sg_deltas`（`12`: +0.0993, `34`: -0.2479, `56`: -0.2205）。
- **选择性路由（`Selective_VLM_UncertainOrDark`）**：以 `train_561` OOF `|p_num - 0.5|` 的 30% 分位阈值（`0.2301`）与 `est_skin_tone == "56"` 为触发条件，测试集触发 52/90 例（57.78%），将 `VLM_CaseRAG` 调用从 180 次减至 104 次（节省 **42.22%**）。

---

## 3. DDI 90 例盲测实测结果

### 3.1 总体性能对比（`../phase10/ddi_benchmark_summary.csv`）

在 90 例独立测试集（23 例恶性、67 例良性）上，`ResNet50_Raw_P0` 在 Spec≥80% 切出的公共初始阴性池包含 62 例，其中初始假阴性 8 例，`K = ceil(0.2 × 62) = 13`。全量测试所有 VLM 对照臂的 `censored_rate` 与 `abstain_rate` 均为 `0.0`，`VLM_CaseRAG` 在 `test-90` 上 A/B 互换相关系数 `r = 0.7737`。

| 对照臂 | AUROC | AUPRC | Brier | Sens@Spec80 | F1@Spec80 | 唯一值 / 最大同分 | API 调用 | FN Capture@K (K=13) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50_Raw_P0` | 0.7294 | 0.5357 | 0.1641 | 0.6522 | 0.5882 | 90 / 1 | 0 | 2/8 (0.250) |
| `ViT_Raw_P0` | 0.7618 | 0.6059 | 0.1515 | 0.6522 | 0.6122 | 90 / 1 | 0 | 3/8 (0.375) |
| `ResNet50_TTA_Bal` | 0.7365 | 0.5481 | 0.1814 | 0.5217 | 0.5455 | 90 / 1 | 0 | 2/8 (0.250) |
| `ViT_TTA_Bal` | 0.7768 | 0.6069 | 0.1657 | 0.6522 | 0.6522 | 90 / 1 | 0 | 3/8 (0.375) |
| `Numeric_Stack` | 0.7664 | 0.6104 | 0.1496 | 0.6087 | **0.6667** | 90 / 1 | 0 | 2/8 (0.250) |
| `Numeric_Stack_FairCal` | 0.7794 | 0.6145 | 0.1440 | 0.6522 | 0.6383 | 90 / 1 | 0 | 3/8 (0.375) |
| `Numeric_Stack_kNN` | 0.7599 | 0.5992 | 0.1505 | 0.6087 | 0.6512 | 90 / 1 | 0 | 3/8 (0.375) |
| `LLM_Old_Discrete` | 0.7398 | 0.5668 | 0.1684 | 0.6522 | 0.6000 | **53 / 5** | 90 | 3/8 (0.375) |
| `VLM_ZeroShot_Crop` | 0.6639 | 0.4526 | 0.1836 | 0.3913 | 0.4000 | 90 / 1 | 180 | 3/8 (0.375) |
| `VLM_CaseRAG` | 0.7823 | 0.5656 | 0.1569 | 0.5217 | 0.5106 | 87 / 2 | 180 | **4/8 (0.500)** |
| `Fusion_Num_VLM` | **0.8352** | 0.5971 | 0.1431 | 0.6957 | 0.6400 | 90 / 1 | 180 | 3/8 (0.375) |
| `Fusion_Num_VLM_FairCal` | 0.8326 | 0.5987 | **0.1409** | 0.6957 | 0.6275 | 90 / 1 | 180 | 3/8 (0.375) |
| `Fusion_SoftGate_pDark` | 0.8306 | **0.6332** | 0.1443 | **0.7391** | 0.6415 | 90 / 1 | 180 | 3/8 (0.375) |
| `Fusion_SoftGate_pDark_FairCal` | 0.8151 | 0.6155 | 0.1489 | 0.6957 | 0.6154 | 90 / 1 | 180 | 3/8 (0.375) |
| `Selective_VLM_UncertainOrDark` | 0.7787 | 0.5631 | 0.1532 | 0.6522 | 0.5882 | 90 / 1 | 104 | 3/8 (0.375) |

从 2,000 次配对 Bootstrap（`../phase10/round2_diagnostics.json`）与对照消融看：
- `VLM_CaseRAG` 相对 `VLM_ZeroShot_Crop` 整体 AUROC 提高 **+0.1184**（95% CI `[-0.0012, 0.2414]`，胜率 **97.35%**），AUPRC 提高 **+0.1130**（95% CI `[-0.0484, 0.2656]`，胜率 91.30%），在 62 例初始阴性池的 `FN Capture@K` 达到全场最高的 **4/8（50.0%）**。
- 加入离线 kNN 特征的 `Numeric_Stack_kNN`（AUROC 0.7599）并未超过 `Numeric_Stack`（0.7664），而融合 `VLM_CaseRAG` 的固定权重臂 `Fusion_Num_VLM` 取得最高 AUROC **0.8352**（相对 `Numeric_Stack` +0.0688，95% CI `[-0.0199, 0.1765]`，胜率 **92.80%**）；加 `FairCal` 的 `Fusion_Num_VLM_FairCal` 取得最低 **Brier = 0.1409**（0.8326 AUROC，相对 `Numeric_Stack` +0.0662，胜率 90.95%）。
- 动态软门控 `Fusion_SoftGate_pDark` 在 `test-90` 上拿到全部 15 个臂中最高的 **AUPRC = 0.6332** 与最高的 **Sens@Spec80 = 0.7391**（17/23 恶性），相对 `Numeric_Stack` 的 ΔAUROC 为 +0.0642（95% CI `[-0.0239, 0.1795]`，胜率 90.70%）、ΔAUPRC +0.0228；相对 `Fusion_Num_VLM` 的 ΔAUROC 为 -0.0045（95% CI `[-0.0224, 0.0129]`，胜率 31.25%），但 ΔAUPRC 高出 **+0.0360**（胜率 66.50%）。

### 3.2 按真实肤色分层公平性（`../phase10/ddi_skin_tone_breakdown.csv`）

下表汇总按真值 `skin_tone` 分层（每组 30 例，恶性 `12`: 7 例、`34`: 9 例、`56`: 7 例）的结果，敏感度在各自全局 `Spec≥80%` 阈值下统计：

| 对照臂 | AUROC (12 / 34 / 56) | Sens@Spec80 (12 / 34 / 56) | Worst Sens | Max-Min Gap | Gap (56 − 12) |
|---|---|---|---:|---:|---:|
| `ResNet50_Raw_P0` | 0.7516 / 0.8519 / 0.5776 | 0.7143 / 0.7778 / 0.4286 | 0.4286 | 0.3492 | -0.2857 |
| `ViT_Raw_P0` | 0.7826 / **0.9577** / 0.4969 | 0.7143 / 0.7778 / 0.4286 | 0.4286 | 0.3492 | -0.2857 |
| `ViT_TTA_Bal` | 0.7888 / 0.9471 / 0.5404 | 0.7143 / 0.7778 / 0.4286 | 0.4286 | 0.3492 | -0.2857 |
| `Numeric_Stack` | 0.7950 / 0.8783 / 0.5776 | 0.7143 / 0.6667 / 0.4286 | 0.4286 | 0.2857 | -0.2857 |
| `Numeric_Stack_FairCal` | 0.7702 / 0.8201 / 0.7329 | 0.7143 / 0.6667 / 0.5714 | 0.5714 | 0.1429 | -0.1429 |
| `Numeric_Stack_kNN` | 0.7702 / 0.8571 / 0.5901 | 0.7143 / 0.6667 / 0.4286 | 0.4286 | 0.2857 | -0.2857 |
| `LLM_Old_Discrete` | 0.7764 / 0.8757 / 0.5466 | 0.7143 / 0.7778 / 0.4286 | 0.4286 | 0.3492 | -0.2857 |
| `VLM_ZeroShot_Crop` | 0.5963 / 0.8783 / 0.3789 | 0.4286 / 0.5556 / 0.1429 | 0.1429 | 0.4127 | -0.2857 |
| `VLM_CaseRAG` | 0.7081 / 0.8519 / **0.7888** | 0.4286 / 0.6667 / 0.4286 | 0.4286 | 0.2381 | **0.0000** |
| `Fusion_Num_VLM` | **0.8447** / 0.9048 / 0.7267 | 0.5714 / 0.7778 / **0.7143** | 0.5714 | 0.2063 | +0.1429 |
| `Fusion_Num_VLM_FairCal` | 0.8137 / 0.8836 / 0.7826 | 0.5714 / 0.7778 / **0.7143** | 0.5714 | 0.2063 | +0.1429 |
| `Fusion_SoftGate_pDark` | 0.8385 / 0.8942 / 0.7267 | **0.7143** / **0.7778** / **0.7143** | **0.7143** | **0.0635** | **0.0000** |
| `Fusion_SoftGate_pDark_FairCal` | 0.8137 / 0.8783 / 0.7329 | 0.5714 / **0.7778** / **0.7143** | 0.5714 | 0.2063 | +0.1429 |
| `Selective_VLM_UncertainOrDark` | 0.7329 / 0.8995 / 0.6398 | 0.5714 / **0.7778** / 0.5714 | 0.5714 | 0.2063 | **0.0000** |

按真值分层的结果明确展示了两点分化：
- **`Fusion_SoftGate_pDark` 实现了最均衡的跨肤色敏感度**：在 `12 / 34 / 56` 三组上同时达到 `0.7143 / 0.7778 / 0.7143`（最差组敏感度 **0.7143**，组间最大差距 `Max-Min Gap` 缩至 **0.0635**，`Gap(56-12) = 0.0000`），相比固定权重融合在不损失深肤色敏感度（均 0.7143）的前提下保住了浅肤色 `12` 组的性能（0.7143 对 0.5714）。
- **`SoftGate` 与 `FairCal` 叠加存在轻微过调**：`Fusion_SoftGate_pDark_FairCal` 在 `SoftGate` 已经对 `56` 组施加高权重（`alpha_g=0.8488`）后，又额外加上负数偏移 `-0.2205`（主要源自 `cal-45` 中 `56` 组仅 5 例良性造成的 `caserag_cal45` 偏移 `-1.5375`），导致 `test-90` 上 AUROC 从 `0.8306` 略降至 `0.8151`，`12` 组敏感度从 `0.7143` 降至 `0.5714`（`Max-Min Gap` 回升至 `0.2063`）。因此实测中 **不加二次 FairCal 的 `Fusion_SoftGate_pDark`** 与 **固定融合加 FairCal 的 `Fusion_Num_VLM_FairCal`** 各具优势：前者敏感度与 AUPRC 最优，后者 Brier 与 AUROC 最稳。

全臂对比图与连续软门控分析图分别见 [ddi_comparison.png](../phase10/ddi_comparison.png) 与 [softgate_curve.png](../phase10/softgate_curve.png)：

![DDI 90例多模态对比与肤色公平性分层](../phase10/ddi_comparison.png)

![SoftGate_pDark连续软门控曲线与分肤色对比](../phase10/softgate_curve.png)

### 3.3 Top-18 结构化复核摘要（`grounded_brief_v3`）

使用 `Fusion_SoftGate_pDark_FairCal` 排出前 18 例（`../phase10/top_k_audit_samples.json`），将 `tool_capability_profile`、`p_dark` 与 `alpha_vlm` 传入 `vlm_grounded_brief`：
- **恶性富集度继续上升**：前 18 例中包含 **12 例真实恶性**（66.7%，相比 Round 1 的 10/18 与固定融合的 11/18 进一步提升），前 3 名全部命中真实恶性（`DDI_585` 鳞癌、`DDI_23` 深肤色蕈样肉芽肿、`DDI_583` 基底细胞癌），而口腔黏膜良性损伤 `DDI_ID=67` 从原本第 1 位顺延至第 4 位。
- **能力边界冲突标志**：VLM 在 18 例中标出 `conflict_flag=True` 共 **3 例**（如第 6 位 `DDI_108` 甲真菌病，`p_dark=0.925, alpha_vlm=0.900`），所有简报与 `est_skin_tone`、`numeric_info` 字段完全一致，且绝不回写排序分。

---

## 4. 局限性与后续方向

1. **小样本统计检验功效边界**：虽然 `Fusion_Num_VLM`（AUROC 0.8352）与 `Fusion_SoftGate_pDark`（AUPRC 0.6332, Sens@Spec80 0.7391）大幅超过所有基线，但 2,000 次配对 Bootstrap 中相对 `Numeric_Stack` 的 ΔAUROC 95% CI 仍略跨零点（`[-0.0199, 0.1765]` 与 `[-0.0239, 0.1795]`），受限于 90 例测试集（23 例恶性，每肤色组仅 7–9 例恶性）。
2. **`est_skin_tone` 跨集泛化落差**：`VisionSkinToneEstimator` 在 `cal-45` 上准确率 0.7556（Macro-F1 0.7597），在 `test-90` 上降至 0.6556（Macro-F1 0.6546）。这也是连续概率软门控 `SoftGate_pDark` 优于硬切 `Selective_VLM` 的原因：软门控对边界样本给出平滑权重，避免因单点分组错误完全丢失 VLM 补偿。
3. **FairCal 与动态门控的耦合**：`cal-45` 每组良性仅 5–14 例，计算出的 VLM 组偏移在 `56` 组方差较大；当门控权重本身已经随 `p_dark` 抬高时，再叠乘线性近似的 FairCal 偏移容易过度平移。后续若有更多独立标注的深肤色验证数据，建议直接联合校准门控后输出，而非分段叠加。
4. **下一步建议**：在保留当前 `contrastive_2m2b` 检索与 `SoftGate_pDark` 架构的基础上，若把通用特征提取器替换为皮肤科本体对齐的多模态底座（如 `MONET`、`DermLIP`），可同时提升 `Numeric_Stack` 基线与肤色估计精度。

---

## 5. 验证与产物清单

- **离线单元测试**：`$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" -m pytest tests -q --basetemp=.runtime/pytest_tmp`，结果 **149 passed, 4 skipped, 0 failed**。
- **密钥与数据边界**：`git grep` 确认全部 git 跟踪文件中 API Key 匹配数为 **0**；只读数据集 `ddi_data/` 无任何文件改动；`.runtime/phase10_vlm/cache.jsonl` 仅追加写入。
- **核心文件**：`../src/skinguard/vlm_audit.py`、`../scripts/phase10_ddi_benchmark.py`、`../tests/test_vlm_audit.py`、`PHASE10_MIRROR_DESIGN.md`、`SkinGuard_架构与方法白话详解.md`、`../phase10/cal45_diagnostics.json`、`../phase10/round2_diagnostics.json`、`../phase10/ddi_benchmark_summary.csv`、`../phase10/ddi_skin_tone_breakdown.csv`、`../phase10/ddi_test_predictions.csv`、`../phase10/top_k_audit_samples.json`、`../phase10/ddi_comparison.png`、`../phase10/softgate_curve.png`。
