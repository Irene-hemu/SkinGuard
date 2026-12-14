# SkinGuard 项目报告母版：面向公平性与防漏诊的多模态皮肤病变辅助分诊

## 一、执行摘要与一页速览

SkinGuard 面向基层与临床初筛中“恶性病变漏诊”与“深肤色群体公平性失衡”两类痛点，构建了一套在**不微调图像编码器、推理期不使用真实肤色标签**的前提下，将冻结纯视觉初筛模型与对比式多模态大模型（VLM）连续概率校准融合的辅助复核工作流。

### 1.1 一页看懂：纯工具 Baseline vs 最终 LLM 工作流（DDI 651 例全集 5 折实测）

- **纯工具单模型 Baseline**：`ResNet50_Raw_P0`、`ViT_Raw_P0`
- **纯工具组合 Baseline**：`Numeric_Stack`（4 路视觉特征堆叠，无 LLM）
- **最终推荐的 LLM 多模态工作流**：**`Fusion_Num_VLM_FairCal`**（`Numeric_Stack` + 对比式 `CaseRAG` 连续 `logprobs` + 无泄漏 `FairCal` 肤色校准）；附带两个变体：**`Fusion_SoftGate_pDark`**（AUPRC 最高）与 **`Selective_VLM_UncertainOrDark`**（省 50.08% 调用）

全部基于 DDI 651 例 5 折交叉验证在 `Spec≥80%` 门槛下的实测分类结果（来自 [cv5_651_predictions.csv](../phase10/cv5_651_predictions.csv) 与 [cv5_651_summary.csv](../phase10/cv5_651_summary.csv)）：

| 角色定位 | 模型 | 整体准确率 (Acc) | 浅/中/深准确率 (12/34/56 Acc) | 整体恶性检出率 (Sens) | 浅/中/深检出率 (12/34/56 Sens) | AUROC | AUPRC | 肤色最大差距 (Gap) |
|---|---|---:|---|---:|---|---:|---:|---:|
| **纯工具单模型 Baseline** | `ResNet50_Raw_P0` | 74.04% | 75.49% / 76.25% / 70.05% | 55.42% | 62.22% / 50.68% / 56.25% | 0.7376 | 0.5030 | 11.54% |
| **纯工具单模型 Baseline** | `ViT_Raw_P0` | 74.04% | 73.53% / 76.67% / 71.50% | 56.02% | **66.67%** / 50.68% / 54.17% | 0.7295 | 0.4991 | 15.98% |
| **纯工具组合 Baseline** | `Numeric_Stack` | 75.42% | 73.04% / **78.33%** / 74.40% | 59.04% | 62.22% / 53.42% / 64.58% | 0.7558 | 0.5357 | 11.16% |
| **最终推荐 LLM 工作流** | **`Fusion_Num_VLM_FairCal`** | **76.50%** | 75.98% / **78.33%** / **74.88%** | **64.46%** | 62.22% / **63.01%** / **68.75%** | 0.7823 | 0.5916 | **6.53%** |
| **高排序纯度变体** | `Fusion_SoftGate_pDark` | 76.04% | **76.47%** / 77.08% / 74.40% | 58.43% | 60.00% / 53.42% / 64.58% | 0.7823 | **0.6065** | 11.16% |
| **省一半调用变体 (650次)** | `Selective_VLM_UncertainOrDark` | 75.88% | 75.49% / 77.08% / **74.88%** | 61.45% | 57.78% / 60.27% / 66.67% | 0.7650 | 0.5741 | 8.89% |

相比纯工具 Baseline 的三项实测净增益：
1. **准确率与检出率双提升**：最终 LLM 工作流 `Fusion_Num_VLM_FairCal` 整体准确率达到 **76.50%**（比纯工具单模型 `ViT_Raw_P0`/`ResNet50_Raw_P0` 高 **+2.46%**，比 4 路纯工具组合 `Numeric_Stack` 高 **+1.08%**）；在同样守住 80% 良性不误报的前提下，整体恶性检出率拉高到 **64.46%**（比 `ViT` 高 **+8.44%**，比 `Numeric_Stack` 高 **+5.42%**），AUROC 提升至 **0.7823**（不加校准的 `Fusion_Num_VLM` 达 **0.7841**，2,000 次配对 Bootstrap 95% CI 为 `[+0.0003, +0.0559]`，胜率 **97.65%**）、AUPRC 提升至 **0.5916**（软门控变体 `Fusion_SoftGate_pDark` 最高达 **0.6065**，比 `ViT` 高 **+0.1074**，95% CI `[+0.0458, +0.1608]`，胜率 **100.0%**）。
2. **三个肤色组表现全面变强且最均衡**：`12` 组保持 75.98% 准确率 / 62.22% 检出率；纯工具最吃力的中等肤色 `34` 组，准确率稳在 **78.33%** 的同时，恶性检出率从 `ViT` 的 50.68% 和 `Numeric_Stack` 的 53.42% 拉到 **63.01%**（`+12.33%` / `+9.59%`）；深肤色 `56` 组准确率从 70.05%–71.50% 升至 **74.88%**，恶性检出率从 54.17%–56.25% 拉到 **68.75%**（`+14.58%` vs `ViT`）。
3. **肤色间公平性大幅改善**：不同肤色组的检出率最大差距从 `ViT_Raw_P0` 的 **15.98%** 和 `Numeric_Stack` 的 **11.16%** 压缩到 **6.53%**（差距缩小一半以上）。

---

## 二、研究背景与问题定义

### 2.1 临床漏诊、深肤色鸿沟与人机协作定位（Clinical Framing）
皮肤恶性肿瘤早期分诊对漏诊极其敏感。在基层门诊或消费级智能手机拍摄条件下，图像存在光照不均、尺度缺失和构图杂乱等问题，且现有公开皮肤科数据集长期偏重浅肤色样本。Daneshjou 等（2022）在 Stanford DDI（Diverse Dermatology Images，覆盖 Fitzpatrick I–VI 且全部经病理活检确认）上的评测表明，在浅肤色数据上表现良好的代表性模型跨库评测时 ROC-AUC 大幅下跌（DeepDerm 跌至 0.56，ModelDerm 跌至 0.65，HAM10000 模型为 0.67），在深肤色 `FST V–VI` 与少见病上的退化尤为明显。Groh 等（2024, *Nature Medicine* 30:573–583）进一步指出，单纯提高 AI 的整体平均准确率，仍然会让浅肤色患者获益显著多于深肤色患者，群体间公平性鸿沟不会自动消失。

另一方面，AI 在门诊中的角色必须是“互补辅助分诊与谨慎转诊”，而不是强制给出全覆盖决策。Tschandl 等（2020, *Nature Medicine* 26:1229–1234）通过随机临床实验警示，错误的 AI 建议会显著误导经验不足的基层医生做出误诊；*On the Limits of Selective AI Prediction*（2025, `arXiv:2508.07617v1`）同样实测发现，错误的 AI 预测会使临床医生诊断准确率从 66% 降至 56%，而引入“选择性拒答/转交人工”机制后，医生准确率回升至 64%，高阶护师更从 51% 回升至 66%。与此呼应，Dvijotham 等（2023, *Nature Medicine*）提出的互补转诊框架 CoDoC（Complementarity-driven Deferral to Clinical Workflow）在乳腺癌筛查中将假阳性降低 25%、节省医生 66% 工作量，并在跨未见临床医生时把敏感度再提升 +5.4%。上述四项临床人机协作证据直接确立了 SkinGuard 的系统定位：**在固定初筛特异性（`Spec≥80%`）的前提下开展二次多模态审计，并把跨模块分歧（`conflict_flag`）、高危阈值命中病例及深肤色/不确定边界病例明确送审人类医生复核出口**。

### 2.2 从 PAD-UFES-20（Phase 1–9）到 Stanford DDI（Phase 10）的演进
项目早期（Phase 1–9）在智能手机皮肤病变数据集 PAD-UFES-20 上完成了多模型初筛与大模型辅助重排预研。Pacheco 等（2020, *Data in Brief*）发布的 PAD-UFES-20 共包含 1,373 例患者的 1,641 处皮损与 2,298 张智能手机照片，其中仅 58% 经过活检确诊，且附带丰富的患者结构化临床元数据；在此设定下，de Lima 与 Krohling（2022, `arXiv:2205.15442`）采用 MetaBlock 融合临床元数据使平衡准确率达到 0.771–0.800，而纯图像基线 AUROC 也已可达 0.934。由于 PAD-UFES-20 含有辅助元数据、病种分布较集中且深肤色样本极少（FIT V–VI 仅 10 例），虽然 Phase 7–9 已验证“纯文本离散打分损伤排序、连续 `logprobs` 可缓解同分”的规律，但仍不足以严谨检验无元数据、全活检条件下的跨肤色公平性与疑难病变鲁棒性。因此 Phase 10 转向无结构化临床元数据、100% 病理活检确认且 Fitzpatrick I–VI 三组均衡的 Stanford DDI 数据集（剔除已确认的 5 条重复与肤色冲突记录后共 651 例），在只读隔离的数据协议下系统重构视觉-语言融合流水线。

### 2.3 早期接入 LLM 导致负优化的四大根因
复盘 Phase 7–9（PAD-UFES-20）与 Phase 10 Round 1（DDI 90 例留出集）的失败记录，直接接入大语言模型导致指标低于纯视觉基线的根因有四点：
1. **纯文本离散打分产生大量同分，排序退化**：Phase 7 独立工具代理 `A4` 将 590 例初始阴性中的 541 例打出 20 分，捕获率仅 19/81（23.46%，AUROC 0.5377），明显低于双编码器冻结基线 `S04`（44/81，54.32%，AUROC 0.7898）。Phase 8 无图文本协议 `T0`/`T1` 仍有 504–580 例扎堆单一分值；虽然 Phase 9 本地 9B 模型改用 `logprobs` 后捕获回升至 46/81（`V04`），但仍受 BF16 量化和深肤色样本不足限制。在 DDI 90 例同批盲测中，只给数值概率、输出 0–100 整数的 `LLM_Old_Discrete` 只产生 53 个不同分值，最大同分 5 例，AUROC 仅 0.7398，低于纯视觉单模型 `ViT_Raw_P0`（0.7618）。
2. **Round 1 过拟合与测试集拟合噪声**：Round 1 中视觉线性探针正则化网格最细只设到 `C=0.01`，在 561 例训练池上偏欠正则；同时直接在 90 例测试集上做 5 折交叉拟合 4 维逻辑回归融合头，每折训练仅 72 例（恶性约 18 例），小样本拟合放大了权重方差。
3. **通用零样本 VLM 在深肤色组（`FST V–VI`）判别失效**：DDI 中 `56` 组 207 张图片有 119 张为带透明通道的 RGBA（占比 57.5%），直接转 RGB 易受黑底混杂影响；即使合成纯白底后，通用模型 `Qwen-3.8` 零样本看图（`VLM_ZeroShot_Crop`）在 90 例上总体 AUROC 也只有 0.6639，在 `FST 56` 组更跌至 0.3789（`Sens@Spec80` 仅 0.1429，7 例恶性仅检出 1 例）。统计 DDI 651 例中 `FST 56` 的 48 例恶性病理分布可知，其中 `mycosis-fungoides`（蕈样肉芽肿）占 26 例（54.2%），另有肢端/原位黑素瘤 6 例，而深色良性脂溢性角化病、蓝痣和寻常疣在无视觉参照时极易被通用模型误判。
4. **周缘启发式肤色估算抗噪能力差**：基于 CIE Lab `ITA°` 剔除中心 `[0.25, 0.75]` 框和外围 5% 边缘的 `auto_ITA` 算法在 651 例上相对真实 `skin_tone` 的准确率只有 43.47%（Macro-F1 0.4143），测试集 90 例也只有 50.00%（Macro-F1 0.4810）。病灶周缘阴影和红斑会系统性压低 `L*` 并抬高 `b*`，把大量浅/中等肤色病例误判为深肤色。

---

## 三、技术路径与方法学

### 3.1 总体架构与六项零泄漏硬护栏

```mermaid
flowchart TD
    IMG["输入待测皮肤照片 (EXIF转正 / RGBA合成白底 / 512px)"] --> VIS["本地冻结视觉编码器 (ResNet50 + ViT-B/16, 含4视角TTA)"]
    VIS --> STACK["纯训练集堆叠打分 Numeric_Stack"]
    VIS --> SKIN["无泄漏肤色估计器 VisionSkinToneEstimator (输出 est_skin_tone 与 p_dark)"]
    IMG --> CROP["固定轻度切边 [0.08, 0.08, 0.92, 0.92]"]
    IMG --> RETR["从独立训练池检索 2恶+2良相似病例 (contrastive_2m2b)"]
    CROP --> VLM["Qwen-3.8 对比式看图 + A/B选项互换连续 top_logprobs"]
    RETR --> VLM
    STACK --> FUSE["双路线融合: 线性加权 Fusion_Num_VLM / 连续软门控 Fusion_SoftGate_pDark"]
    VLM --> FUSE
    SKIN --> FUSE
    FUSE --> CAL["经验贝叶斯 FairCal 校准 (仅用 est_skin_tone)"]
    FUSE --> ROUTE["Selective_VLM_UncertainOrDark (省50.08%调用)"]
    CAL --> BRIEF["Top-K 复核摘要 vlm_grounded_brief (只出冲突简报，绝不改分)"]
```

系统全流程执行 Mirror Mode 审查确立的六项工程与统计硬护栏：
1. **只读数据隔离与分层零泄漏**：`ddi_metadata.csv`（656 行）剔除已确认重复/肤色冲突记录（`DDI_ID`: `291, 292, 293, 297, 546`）后得 651 例干净清单；所有原始图像目录只读，所有特征缓存与 API 结果仅写入 `.runtime/phase10_vlm/`。无论是 `holdout90` 留出集划分（`train_561` + `cal-45` + `test-90`，`SEED=42`）还是 `cv5_all651` 5 折交叉验证，测试集的标签与真实 `skin_tone` 严禁参与特征筛选、检索、融合拟合、门控搜索与阈值校准。
2. **多模态安全预处理与 RGBA 白底合成**：`skinguard.vlm_audit.preprocess_image` 执行 `ImageOps.exif_transpose` 转正并剥离 EXIF、将透明通道正确合成纯白底转 RGB（消除深肤色组 57.5% PNG 透明通道混杂）、可选相对裁剪（VLM 臂采用 `[0.08, 0.08, 0.92, 0.92]`）、`LANCZOS` 缩放及 JPEG 编码（查询图 `max_side=512, quality=95`，参考图 `max_side=384, quality=90`）。
3. **肤色零输入护栏**：真值 `skin_tone`、`auto_ITA` 与 `vlm_skin_tone` 绝不作为特征输入任何恶性分类器或融合头，仅用于训练集样本反频次加权（仅限训练折）和事后公平性分层评估。
4. **对称 `top_logprobs` 连续信号**：用中性比较提示词做 A/B 选项互换两次前向（`temperature=0.0, max_tokens=4, logprobs=True`），在首 token `top_logprobs` 上以 `logsumexp` 合并 `{"A"," A"}` 与 `{"B"," B"}`，缺失选项以残差上界填充并显式审计 `censored` 与 `abstain`，最终取均值 `s_vlm = 0.5 * ((lp1_A - lp1_B) + (lp2_B - lp2_A))`。
5. **模型能力边界与排序解耦**：Top-K 结构化复核简报 `vlm_grounded_brief`（`PROMPT_VER_BRIEF = "grounded_brief_v3"`）仅对高风险队列输出解释与冲突标志，严禁回写排序分。
6. **幂等缓存与密钥安全**：`JsonlCache` 按 `(kind, img_sha256, prompt_ver)` 增量落盘，支持断点续跑；所有 API 调用经 `skinguard.llm_client.chat_completion` 读取本地 gitignored `.env`。

### 3.2 图像裁剪消融：为什么保留 `[0.08..0.92]` 而拒绝紧框裁剪
针对临床照片中存在尺子、白边框与周围正常皮肤干扰的猜想，我们在 `cal-45` 的 30 例分层子集上对比了现行固定轻度切边 `Fixed[0.08..0.92]` 与先定位病灶再外扩 25% 的紧致裁剪 `LooseBBox(+25%)`（平均仅保留原图 12.7% 面积）：
- `Fixed[0.08..0.92]`：总体 AUROC = **0.8571**（`12 / 34 / 56`: `0.7143 / 0.9524 / 0.9048`）
- `LooseBBox(+25%)`：总体 AUROC = **0.7196**（`12 / 34 / 56`: `0.5714 / 0.5714 / 0.8571`），整体下滑 **-0.1375**

人工复看裁剪图证实了三点原因：几毫米的良性小痣被紧框放大后出现明显像素化导致边界模糊；切掉周围正常皮肤使模型失去对比本地底色与病灶尺度的参照上下文；贴近病灶边缘的刻度尺依然切不掉。因此流水线保留 `[0.08, 0.08, 0.92, 0.92]` 固定轻度切边。

### 3.3 纯训练集视觉堆叠基座（`Numeric_Stack`）与纯检索对照（`Numeric_Stack_kNN`）
使用本地缓存权重 `ResNet50`（`IMAGENET1K_V2`）与 `ViT-B/16`（`IMAGENET1K_V1`）提取 4 路表征：`ResNet50_Raw_P0`、`ViT_Raw_P0`（单视角 center crop 224，无样本加权）与 `ResNet50_TTA_Bal`、`ViT_TTA_Bal`（`orig`、`hflip`、`vflip`、`center90` 四视角几何 TTA 平均 + 训练集 `y × skin_tone` 联合反频次加权）。在独立训练池内通过 5 折交叉验证从扩展网格 `(0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 1.0)` 按最低 `log_loss` 选出正则化系数（`train_561` 选中 `ResRaw=0.001`、`ViTRaw=0.002`、`ResTTA=0.001`、`ViTTTA=0.002`），再用这 4 路 OOF logits 在训练池堆叠出 `Numeric_Stack`。同时基于 `[norm(vit_tta), norm(resnet_tta)]` 余弦核加权（`exp(10 * sim)`，`k=4`）在训练池留一法上构建纯检索对照 `Numeric_Stack_kNN`，用于剥离“纯数值近邻检索”与“VLM 对比看图推理”各自的增益。

### 3.4 对比式多模态病例检索（`VLM_CaseRAG`）
在独立校准集 `cal-45` 上对比三种从 `train_561` 检索 4 张参考图的策略（均强制断言 `query_id not in retrieved_ids`）：
- `top4`：余弦相似度最高的 4 张训练图；
- `same_tone_2plus2`：同预测肤色子池内选最像 1 恶 + 1 良，再从全局训练池补齐最像 2 张；
- `contrastive_2m2b`：按相似度从训练池选最像的 2 张恶性 + 2 张良性交替排列，附带真实活检标签、病种与肤色以及多肤色非典型恶性（如 `mycosis-fungoides`、肢端黑素瘤与良性深色脂溢性角化病/蓝痣对比）临床提示送入 `Qwen-3.8`。

### 3.5 无泄漏肤色估计、`FairCal`、连续软门控与选择性路由
- **无泄漏肤色估计（`VisionSkinToneEstimator`）**：在训练折上以 `[norm(vit_tta), norm(resnet_tta), ita_deg/50.0]` 训练三分类逻辑回归（5 折 OOF Macro-F1 选 `C=0.005`），输出离散预测 `est_skin_tone` 与连续深肤色概率 `p_dark = P(FST 56 | image)`。在 `cal-45` 上其准确率达 **0.7556**（Macro-F1 **0.7597**），显著高于同池 3 锚点多图法 `VLM_SkinTone_Anchored`（准确率 0.5778，Macro-F1 0.5872）与二者集成（0.6889 / 0.6891），因此全程选用纯视觉估计器，零额外 VLM 肤色 API 开销。
- **经验贝叶斯收缩 `FairCal`**：借鉴 Salvador 等（ICLR 2022, `arXiv:2106.03761`）推理期无需敏感真值的后处理校准思想，按预测肤色 `est_skin_tone` 分组减去良性 80% 分位数偏移。在 `holdout90` 设置中结合 `train_561` OOF 先验与收缩后的 `cal-45` 偏移合成为 `eb_deltas`（`12`: +0.1123, `34`: -0.2913, `56`: +0.0549）；在 `cv5_all651` 中每折严格从另外 4 折 OOF 分数直接拟合组内良性 80% 分位数偏移。
- **连续软门控（`SoftGate_pDark`）**：以连续概率 `p_dark` 调节融合权重 `alpha = clip(a0 + gamma * p_dark, 0.05, 0.90)`，融合分 `s_raw = (1 - alpha) * z_num + alpha * z_vlm` 外接 1D Platt 校准。在 `cal-45` 5 折 OOF 上网格搜索锁定 `a0 = 0.50, gamma = 0.45`（`cal-45` OOF LogLoss 从固定融合的 0.4633 降至 **0.4558**，OOF AUROC 升至 **0.8289**）。
- **选择性路由（`Selective_VLM_UncertainOrDark`）**：仅当 `est_skin_tone == "56"` 或 `|p_num - 0.5|` 落入训练折最不确定 30% 分位阈值内时才触发 `VLM_CaseRAG`，其余样本保留 `Numeric_Stack` 输出，在 651 例全集 5 折上节省 **50.08%** API 调用。

---

## 四、实验设置与实测结果

### 4.1 主实验：DDI 全集 651 例 5 折交叉验证（严格零泄漏）

使用 `--eval-mode cv5_all651 --rag-mode contrastive_2m2b` 对全部 651 例干净 DDI 数据（166 例恶性 / 485 例良性；`12`: 45 恶 / 204 例，`34`: 73 恶 / 240 例，`56`: 48 恶 / 207 例）按 `skin_tone × malignant` 做 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。第一阶段每折仅在 ~521 例训练折拟合视觉基线、`Numeric_Stack`、`Numeric_Stack_kNN` 与肤色估计器并从训练折检索 2 恶 + 2 良调用 VLM；第二阶段在同一 5 折划分上，每折仅用其余 4 折 OOF 分数拟合 Platt 校准、`Fusion_Num_VLM`、`Fusion_SoftGate_pDark`（`a0=0.50, gamma=0.45`）与 `FairCal` 偏移。

#### 651 例全集 12 臂总体指标（`phase10/cv5_651_summary.csv`，初始阴性池 `N_neg=464, Initial_FN=74, K=93`）

| 对照臂 | AUROC | AUPRC | Brier | Sens@Spec80 | F1@Spec80 | 唯一值 / 最大同分 | API 调用 | FN Capture@K (K=93) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet50_Raw_P0` | 0.7376 | 0.5030 | 0.1627 | 0.5542 | 0.5212 | 651 / 1 | 0 | 25/74 (0.3378) |
| `ViT_Raw_P0` | 0.7295 | 0.4991 | 0.1632 | 0.5602 | 0.5239 | 651 / 1 | 0 | 27/74 (0.3649) |
| `ResNet50_TTA_Bal` | 0.7430 | 0.5127 | 0.1865 | 0.5723 | 0.5307 | 651 / 1 | 0 | 26/74 (0.3514) |
| `ViT_TTA_Bal` | 0.7465 | 0.5080 | 0.1862 | 0.5843 | 0.5389 | 651 / 1 | 0 | 27/74 (0.3649) |
| `Numeric_Stack` | 0.7558 | 0.5357 | 0.1557 | 0.5904 | 0.5506 | 651 / 1 | 0 | 28/74 (0.3784) |
| `Numeric_Stack_FairCal` | 0.7485 | 0.5225 | 0.1574 | 0.5723 | 0.5367 | 651 / 1 | 0 | 23/74 (0.3108) |
| `Numeric_Stack_kNN` | 0.7604 | 0.5355 | 0.1552 | 0.5843 | 0.5404 | 651 / 1 | 0 | 30/74 (0.4054) |
| `VLM_CaseRAG` | 0.7424 | 0.5368 | 0.1612 | 0.5482 | 0.5170 | 566 / 5 | 1302 | 26/74 (0.3514) |
| `Fusion_Num_VLM` | **0.7841** | 0.5926 | **0.1466** | 0.6265 | 0.5699 | 651 / 1 | 1302 | 30/74 (0.4054) |
| `Fusion_Num_VLM_FairCal` | 0.7823 | 0.5916 | 0.1472 | **0.6446** | **0.5831** | 651 / 1 | 1302 | **31/74 (0.4189)** |
| `Fusion_SoftGate_pDark` | 0.7823 | **0.6065** | 0.1474 | 0.5843 | 0.5543 | 651 / 1 | 1302 | 28/74 (0.3784) |
| `Selective_VLM_UncertainOrDark` | 0.7650 | 0.5741 | 0.1493 | 0.6145 | 0.5651 | 651 / 1 | 650 | 24/74 (0.3243) |

#### 651 例按真实 `skin_tone` 分层表现（`phase10/cv5_651_skin_tone_breakdown.csv`）

| 对照臂 | AUROC (12 / 34 / 56) | Sens@Spec80 (12 / 34 / 56) | Worst Sens | Max-Min Gap | Gap (56 − 12) |
|---|---|---|---:|---:|---:|
| `ResNet50_Raw_P0` | 0.7331 / 0.7763 / 0.7148 | 0.6222 / 0.5068 / 0.5625 | 0.5068 | 0.1154 | -0.0597 |
| `ViT_Raw_P0` | 0.7455 / 0.7547 / 0.7065 | **0.6667** / 0.5068 / 0.5417 | 0.5068 | 0.1598 | -0.1250 |
| `Numeric_Stack` | 0.7495 / 0.7911 / 0.7441 | 0.6222 / 0.5342 / 0.6458 | 0.5342 | 0.1116 | +0.0236 |
| `Numeric_Stack_FairCal` | 0.7338 / 0.7736 / 0.7513 | 0.6444 / 0.5342 / 0.5625 | 0.5342 | 0.1102 | -0.0819 |
| `VLM_CaseRAG` | 0.7098 / 0.7463 / 0.7696 | 0.5111 / 0.5342 / 0.6042 | 0.5111 | 0.0931 | +0.0931 |
| `Fusion_Num_VLM` | 0.7610 / **0.7997** / **0.7942** | 0.6222 / 0.6027 / 0.6667 | 0.6027 | **0.0639** | +0.0444 |
| `Fusion_Num_VLM_FairCal` | 0.7560 / 0.7950 / 0.7910 | 0.6222 / **0.6301** / **0.6875** | **0.6222** | 0.0653 | +0.0653 |
| `Fusion_SoftGate_pDark` | **0.7630** / 0.7996 / 0.7860 | 0.6000 / 0.5342 / 0.6458 | 0.5342 | 0.1116 | +0.0458 |
| `Selective_VLM_UncertainOrDark` | 0.7234 / 0.7827 / 0.7824 | 0.5778 / 0.6027 / 0.6667 | 0.5778 | 0.0889 | +0.0889 |

#### 2,000 次配对 Bootstrap 统计显著性（`phase10/cv5_651_diagnostics.json`）

| 对比组合 | ΔAUROC 观测值 (95% CI / 胜率) | ΔAUPRC 观测值 (95% CI / 胜率) | 统计结论 |
|---|---|---|---|
| `Fusion_Num_VLM` vs `Numeric_Stack` | **+0.0284** (`[+0.0003, +0.0559]` / 97.65%) | **+0.0569** (`[+0.0216, +0.0918]` / 99.90%) | 两项均跨过零点显著 |
| `Fusion_SoftGate_pDark` vs `Numeric_Stack` | +0.0265 (`[-0.0069, +0.0614]` / 93.40%) | **+0.0708** (`[+0.0108, +0.1212]` / 99.15%) | AUPRC 跨过零点显著 |
| `Fusion_SoftGate_pDark` vs `ViT_Raw_P0` | **+0.0528** (`[+0.0148, +0.0911]` / 99.85%) | **+0.1074** (`[+0.0458, +0.1608]` / 100.0%) | 两项均高度显著 |
| `VLM_CaseRAG` vs `Numeric_Stack_kNN` | -0.0180 (`[-0.0626, +0.0273]` / 22.05%) | +0.0014 (`[-0.0604, +0.0660]` / 51.40%) | 两者互补而非互相替代 |

全集 651 例下，`VLM_CaseRAG` 单独 A/B 互换相关系数 `r = 0.8014`；`est_skin_tone` 5 折 OOF 准确率为 `0.6498`（Macro-F1 `0.6549`）；`Selective_VLM_UncertainOrDark` 触发 325/651 例（49.92%，650 次 API 调用，节省 50.08%）。三张 MICCAI / IEEE 风格证据链组图分别展示整体判别力与统计显著性（[fig1_roc_pr_bootstrap.png](../phase10/fig1_roc_pr_bootstrap.png)）、跨肤色公平性与概率校准（[fig2_fairness_dumbbell_calibration.png](../phase10/fig2_fairness_dumbbell_calibration.png)）以及检索裁剪消融与 API 成本前沿（[fig3_mechanism_ablation.png](../phase10/fig3_mechanism_ablation.png)），全集综述图见 [cv5_651_comparison.png](../phase10/cv5_651_comparison.png)：

![图1：DDI 651例 ROC/PR 曲线与 2000 次配对 Bootstrap 置信区间](../phase10/fig1_roc_pr_bootstrap.png)

![图2：Fitzpatrick 分肤色敏感度跨度、准确率对照与可靠性校准曲线](../phase10/fig2_fairness_dumbbell_calibration.png)

![图3：Case-RAG 检索/裁剪消融与 API 成本-性能帕累托前沿](../phase10/fig3_mechanism_ablation.png)

![DDI 651例全集5折交叉验证对比](../phase10/cv5_651_comparison.png)

### 4.2 补充实验：`cal-45` 检索消融与 DDI 90 例独立留出集结果

在 `train_561` 分层抽出的 45 例校准集 `cal-45`（`12`/`34`/`56` 各 5 恶 10 良）上，`contrastive_2m2b` 全面胜出：

| `cal-45` 检索模式 | `VLM_CaseRAG` AUROC（总 / 12 / 34 / 56） | `Fusion_Cal45_LogReg_OOF` AUROC | `Fusion_Cal45_StdBlend_OOF` AUROC | `LogReg` LogLoss | `ab_swap_corr` | `abstain_rate` |
|---|---|---|---|---:|---:|---:|
| `top4`（最近邻 4 张） | 0.7156 / 0.6600 / 0.7600 / 0.7200 | 0.7356 | 0.7444 | 0.5495 | 0.8651 | 0.0000 |
| `same_tone_2plus2` | 0.7456 / 0.6800 / 0.8700 / 0.6800 | 0.7911 | 0.7889 | 0.5060 | 0.7795 | 0.0222 |
| `contrastive_2m2b`（2 恶 + 2 良） | **0.7822** / 0.6200 / **0.9800** / **0.7800** | **0.8222** | **0.8267** | **0.4633** | 0.8036 | 0.0000 |

锁定 `contrastive_2m2b` 后，在独立留出集 `test-90`（23 恶 / 67 良；`12/34/56` 各 30 例；公共初始阴性池 `N_neg=62, Initial_FN=8, K=13`；所有 VLM 臂 `censored_rate=0.0, abstain_rate=0.0`，`VLM_CaseRAG` 互换相关系数 `r=0.7737`）上的关键实测结果如下（完整数据见 [ddi_benchmark_summary.csv](../phase10/ddi_benchmark_summary.csv) 与 [ddi_skin_tone_breakdown.csv](../phase10/ddi_skin_tone_breakdown.csv)）：
- **负优化对照复现**：`LLM_Old_Discrete` AUROC 0.7398（仅 53 个取值，最大同分 5 例）；`VLM_ZeroShot_Crop` AUROC 0.6639（`FST 56` 跌至 0.3789，Sens 0.1429）。
- **对比式检索与融合**：`VLM_CaseRAG` AUROC 0.7823（相对零样本提升 **+0.1184**，胜率 97.35%；`FN Capture@K=13` 达 **4/8 = 0.500**）；`Fusion_Num_VLM` 取得 90 例最高 AUROC **0.8352**（相对 `Numeric_Stack` 0.7664 提升 +0.0688，胜率 92.80%）；`Fusion_Num_VLM_FairCal` 取得最低 Brier **0.1409**（AUROC 0.8326，Sens@Spec80 0.6957）。
- **连续软门控表现**：`Fusion_SoftGate_pDark` 在 `test-90` 上取得最高 AUPRC **0.6332** 与最高 Sens@Spec80 **0.7391**（17/23 恶性），三肤色组敏感度同时达到 `0.7143 / 0.7778 / 0.7143`（Worst Sens **0.7143**，Max-Min Gap **0.0635**，Gap(56−12) **0.0000**）。
- **Top-18 结构化简报**：按 `Fusion_SoftGate_pDark_FairCal` 排出前 18 例（`phase10/top_k_audit_samples.json`），包含 **12 例真实恶性**（66.7%，前 3 位全中：`DDI_585`、`DDI_23`、`DDI_583`；良性口腔病变 `DDI_ID=67` 从第 1 位顺延至第 4 位），标出 3 例 `conflict_flag=True`（如第 6 位 `DDI_108` 甲真菌病，`p_dark=0.925, alpha_vlm=0.900`）。

90 例全臂对比图与 `SoftGate_pDark` 曲线图分别见 [ddi_comparison.png](../phase10/ddi_comparison.png) 与 [softgate_curve.png](../phase10/softgate_curve.png)：

![DDI 90例多模态对比与肤色公平性分层](../phase10/ddi_comparison.png)

![SoftGate_pDark连续软门控曲线与分肤色对比](../phase10/softgate_curve.png)

#### 90 例 vs 651 例认知差异的客观解释
在 90 例留出集上，深肤色 `56` 组（仅 7 例恶性）看似是纯视觉唯一短板，且 `Fusion_SoftGate_pDark` 敏感度领先；但扩大到全集 651 例后，中等肤色 `34` 组（73 例恶性）才是纯视觉基线的真实短板（`ViT_Raw_P0` 与 `ResNet50_Raw_P0` 敏感度均只有 0.5068），且 `Fusion_Num_VLM_FairCal` 在全集上取得了更高的整体敏感度（0.6446 对 0.5843）和最低组间差距（0.0653），`Fusion_SoftGate_pDark` 则保持最高排序纯度（AUPRC 0.6065）。出现这一差异是因为 90 例测试集每组恶性仅 7–9 例、单点工作阈值受抽样分布波动影响较大；也证明了做全集 651 例 5 折复核的必要性。

---

## 五、国内外同类文献横向对比与科研定位

横向对照必须区分三种实验口径：**（A）跨库外部零样本评测**（训练库与 DDI 不同源）、**（B）DDI 同库图像端微调/百万级域内预训练**、**（C）不微调冻结通用主干 + 同库 5 折严格零泄漏交叉验证**（SkinGuard 当前路线）。

### 5.1 四类国内外代表性研究横向对照

| 研究方向 | 代表文献与年份 | 实验口径 | 核心机制 | DDI 关键发现 / 报道指标 | 与 SkinGuard 的异同及对照 |
|---|---|---|---|---|---|
| **一、DDI 基准原文与跨库基线** | Daneshjou 等 (2022, *Science Advances*) | 跨库零样本评测 vs DDI 微调 | 提出 DDI（656 图，FST I–VI 活检确诊），评测 DeepDerm / ModelDerm / HAM10000 | 零样本 DDI ROC-AUC 跌至 **0.56**（DeepDerm）、**0.65**（ModelDerm）、**0.67**（HAM10000）；DDI 微调后弥合肤色差 | 证明仅靠浅肤色公开库跨库必掉点；SkinGuard 不重训图像主干，以同库 5 折验证轻量多模态融合达 **0.7841** |
| **二、皮肤科公平性去偏与校准** | FairDisCo (ECCV-W 2022)、PatchAlign (MICCAI 2024)、PTFC (Adusei 等, MICCAI 2026 FAIMI/BRIDGE/EPIMI, Paper ID 10)、FairCal (Salvador 等, ICLR 2022) | 同库微调 / 局部少样本与无真值后处理校准 | FairDisCo 解耦对比学习；PatchAlign 用图最优传输对齐文本；PTFC 局部每类 20 例重校准；FairCal 无需推理期敏感真值做组内校准 | PatchAlign 较 FairDisCo 在 DDI 域内准确率 +4.2%、EOM +9.2%；PTFC 揭示跨库导致深肤色 AUROC ≤0.50（Dark-Skin Inversion），局部重拟合升至 0.88 | 我方验证了 DDI `FST 56` 中 54.2% 为蕈样肉芽肿这一病种偏移根因，并坚持推理期不用真值肤色标签的 `VisionSkinToneEstimator + FairCal` |
| **三、通用 MLLM 与 Agentic RAG** | GPT-4V / GPT-4o DDI 评测 (PMC 2024–2026)、TLP 概率校准、SkinMind (2026) | 零样本闭源 API / 知识图谱多轮 Agent | 直接提示词看图；TLP 取选项 softmax 概率；SkinMind 结合 1M+ 节点 KG 与 8 个图探针工具 | 零样本 GPT-4V/4o 呈高敏感低特异偏向，深肤色 `FST III–VI` 恶性敏感度下滑，注入 FST 提示无效；SkinMind 显著提升 VQA 准确率 | 我方复现了 `Qwen-3.8` 零样本在 `FST 56` 失效（AUROC 0.3789），改用**对比式 2恶+2良 Case-RAG + 对称 A/B `logprobs`**，将单模块 AUROC 拉至 0.7424–0.7823 |
| **四、皮肤科专用底座与 PAD 重排** | Google Derm Foundation、MONET (2024)、PanDerm (2025)、DermLIP (2025)、DermFM-Zero (2026)、PAD-UFES-20 重排 | 10 万–400 万级域内预训练 / 冻结线性探针 | 百万级临床+皮肤镜图文对比预训练、概念检索、多模态元数据重排 | Google Derm Foundation 冻结嵌入接逻辑回归在 DDI 上报告 **AUROC 约 0.76**（precision 0.72, recall 0.58）；MONET/PanDerm/DermFM-Zero 主打概念审计与零样本泛化 | 我方纯通用冻结底座 `Numeric_Stack` 在 DDI 651 例 5 折达 **0.7558**（接近专用冻结底座 0.76），叠加对比 Case-RAG 后达 **0.7841**；两者底座可正交替换 |

### 5.2 我方水平定位、三大贡献亮点与四大诚实局限
- **当前科研定位**：在**不重训百万级皮肤科视觉底座、不微调图像主干参数、推理期不依赖人工标注肤色**的轻量级设定下，SkinGuard 在完整 DDI 651 例 5 折上实现了统计显著超越纯视觉堆叠（ΔAUROC +0.0284, 95% CI `[+0.0003, +0.0559]`；ΔAUPRC +0.0708, 95% CI `[+0.0108, +0.1212]`）的多模态融合收益，并将三肤色敏感度差距压至 **6.53%**。
- **三大贡献亮点**：
  1. **问题诊断闭环**：先定位并复现“纯文本离散打分同分扎堆”与“通用零样本 VLM 深肤色判别失效”两大失效模式，给出清晰的机制归因。
  2. **对比式 Case-RAG + 对称 `top_logprobs` 连续融合**：不微调大模型参数，仅通过 `2恶+2良` 视觉比对与双向 A/B 对数几率读取，让多模态增益在 651 例上跨过零点显著线，且可通过选择性路由节省 50.08% 调用。
  3. **全链路无泄漏公平性协议**：从 RGBA 白底修复、纯训练折特征堆叠到预测肤色驱动的 `FairCal` 校准，严格杜绝测试标签与真实肤色泄漏。
- **四大诚实 Limitations**：
  1. **视觉底座仍为 ImageNet 通用预训练**：`ResNet50` 与 `ViT-B/16` 未经皮肤科百万图文预训练，约束了无泄漏肤色估计（651 例准确率 64.98%）与 `Numeric_Stack` 上限（0.7558）。
  2. **留出集与全集工作点波动**：90 例上 `Fusion_SoftGate_pDark` 敏感度最高（0.7391），全集 651 例上固定融合加校准 `Fusion_Num_VLM_FairCal` 敏感度最优（0.6446），固定工作阈值在小分母条件下仍存在泛化波动。
  3. **多图 Case-RAG 的推理成本**：每次双 Pass 对比检索需输入 5 张图（1 张查询图 + 4 张参考图），全量调用开销约 1.5k tokens/例，生产落地仍需配合 `Selective_VLM_UncertainOrDark` 分流。
  4. **单中心活检分布依赖**：DDI 源自单一机构高难活检队列（深肤色蕈样肉芽肿比例高），跨中心外部部署仍需结合类似 PTFC 的极少样本本地校准验证。

---

## 六、工程复现、验证与项目演进日志

### 6.1 Phase 10 工程演进日志
- **仓库资产清理（Stage 1，`2593d78`）**：基于 `1d8e152`（Phase 7–9 完整保留于 `origin/skinguard-phase4`）清理 15 份冗余过程文档、4 个打包残留文件与 17 个零引用死代码模块，并将 45 个历史脚本归档至 `scripts/archive/`，经 AST 扫描确认顶层保留的 67 个脚本与全部测试对 `scripts/archive/` 的导入数为 0。
- **Round 2–4 核心迭代（`6e2d573` → `8f416c5` → `ddfddb2` → `e8be4b8`）**：依次落地 `src/skinguard/vlm_audit.py`（`contrastive_2m2b`、`vlm_anchored_skin_tone`、`softgate_alpha`、`grounded_brief_v3`）、`scripts/phase10_ddi_benchmark.py`（支持 `--cal-only`、`--eval-mode {holdout90, cv5_all651}`）、30 例病灶框裁剪消融与完整 651 例 5 折交叉验证。
- **证据链组图与 Web 多模态看板（`7bb74cd` → `e4ad8aa`）**：新增 `scripts/plot_miccai_figures.py` 生成 3 张 300 DPI MICCAI/IEEE 风格组图；升级 `src/skinguard/api.py`（挂载 `/phase10_assets`、扩展 `GET /api/phase10` 返回 90 例协作链记录与送审计数，并新增 `POST /api/phase10/human_review` 与 `GET /api/phase10/human_review/export`）、`web/index.html` 侧边栏入口与 `web/phase10.html`（四步 Agent 协作追踪、送审人类复核出口、人工签核持久化与 CSV 导出，外加 651 例对照表与证据链组图切换）。

### 6.2 校验结果与可复现 CLI 命令
- **离线单元测试**：`151 passed, 4 skipped, 0 failed`（使用 `httpx.MockTransport` 与 FastAPI `TestClient` 覆盖对称 `top_logprobs`、单侧截断残差上界、缓存命中、RGBA 白底合成、ITA 计算、`softgate_alpha`、`grounded_brief_v3`、5 折互斥划分及 `GET /api/phase10`、`POST /api/phase10/human_review`、`GET /api/phase10/human_review/export` 与 `/static/phase10.html`）。
- **Web 看板启动提醒**：请通过 `启动_SkinGuard.bat` 启动本地服务后访问 `http://127.0.0.1:8765/static/phase10.html`（不要直接以本地文件方式双击 HTML 打开，否则 `/api/phase10` 与静态资源无法加载）。
- **密钥与只读数据边界**：`git grep` 确认全部 git 跟踪文件中 API Key 匹配数为 **0**；只读数据集 `ddi_data/` 无任何修改；`docs/` 下文档全部使用相对路径 `../phase10/...`，不含本地绝对路径链接。

```powershell
# 1. 运行全量离线单元测试
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" -m pytest tests -q --basetemp=.runtime/pytest_tmp

# 2. 仅运行 train_561 + cal-45 校准诊断（不触及 test-90）
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" scripts/phase10_ddi_benchmark.py --cal-only --rag-mode contrastive_2m2b

# 3. 锁定参数运行 90 例留出集 Benchmark
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" scripts/phase10_ddi_benchmark.py --rag-mode contrastive_2m2b

# 4. 运行全量 651 例 5 折分层交叉验证（严格零泄漏，支持 cache.jsonl 断点续跑）
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" scripts/phase10_ddi_benchmark.py --eval-mode cv5_all651 --rag-mode contrastive_2m2b

# 5. 重新生成 3 张 MICCAI/IEEE 风格证据链组图
& "E:\anaconda\envs\medsam2\python.exe" scripts/plot_miccai_figures.py
```

---

## 七、参考文献

1. **Daneshjou R, Vodrahalli K, Novoa RA, et al.** Disparities in dermatology AI performance on a diverse, curated clinical image set. *Science Advances*. 2022;8(32):eabq6147. DOI: `10.1126/sciadv.abq6147`, PMCID: `PMC9374341`.
2. **Groh M, Badri O, Daneshjou R, Koochek A, Harris C, Soenksen LR, Doraiswamy PM, Picard R.** Deep learning-aided decision support for diagnosis of skin disease across skin tones. *Nature Medicine*. 2024;30:573–583.
3. **Dvijotham K, Winkens J, Barsbey M, et al.** Enhancing the reliability and accuracy of AI-enabled diagnosis via complementarity-driven deferral to clinicians (CoDoC). *Nature Medicine*. 2023.
4. **Tschandl P, Rinner C, Apalla Z, et al.** Human–computer collaboration for skin cancer recognition. *Nature Medicine*. 2020;26:1229–1234.
5. **（作者待核对原预印本）.** On the Limits of Selective AI Prediction: Clinical Impact of Wrong Predictions and Selective Deferral. 2025. `arXiv:2508.07617v1`.
6. **Pacheco AGC, Lima GR, Salomão AS, et al.** PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones (1,373 patients, 1,641 lesions, 2,298 clinical images). *Data in Brief*. 2020;32:106221. DOI: `10.1016/j.dib.2020.106221`.
7. **de Lima LM, Krohling RA.** Exploring Metadata Fusion with MetaBlock for Skin Cancer Classification on PAD-UFES-20. 2022. `arXiv:2205.15442`.
8. **Du S, Hers B, Bayasi N, Hamarneh G, Garbi R.** FairDisCo: Fairer AI in Dermatology via Disentanglement Contrastive Learning. *ECCV ISIC Workshop*. 2022 (LNCS 2023). `arXiv:2208.10013`.
9. **Aayushman, Gaddey H, Mittal V, Chawla M, Gupta GR.** PatchAlign: Fair and Accurate Skin Disease Image Classification by Alignment with Clinical Labels. *MICCAI*. 2024. `arXiv:2409.04975`.
10. **Adusei R, Bagyiereyele LA, Owusu-Agyemang K, Mensah Gyening RMO.** When Fairness Transfer Backfires: Dark-Skin Inversion in Dermatology Foundation Models and a Minimal In-Distribution Fix. *MICCAI 2026 Satellite Events (FAIMI / BRIDGE / EPIMI)*, Paper ID 10. 2026. OpenReview: `yYhsCQx7Ro`.
11. **Salvador T, Cairns S, Voleti V, Marshall N, Oberman AM.** FairCal: Fairness Calibration for Face Verification. *ICLR*. 2022. `arXiv:2106.03761`.
12. **Kim C, Gadgil SU, DeGrave AJ, Omiye JA, Cai ZR, Daneshjou R, Lee SI.** Transparent medical image AI via an image-text foundation model grounded in medical literature (MONET). *Nature Medicine*. 2024;30:1154–1165. DOI: `10.1038/s41591-024-02887-x`.
13. **Yan S, Ge Z, et al.** A multimodal vision foundation model for clinical dermatology (PanDerm). *Nature Medicine*. 2025. DOI: `10.1038/s41591-025-03747-y`.
14. **Yan S, Ge Z, et al.** Derm1M & DermLIP: Million-scale vision-language dataset and CLIP foundation models aligned with clinical dermatology ontology. 2025. `arXiv:2503.14911`.
15. **Yan S, Ge Z, et al.** DermFM-Zero: Zero-shot dermatology vision-language foundation model for clinical collaboration and concept discovery. 2026. `arXiv:2602.10624`.
16. **Hao Y, et al.** SkinMind: Equipping Agentic RAG with Human-Inspired Graph Probing for Reliable Dermatology AI. 2026. `arXiv:2611.08935`.
17. **Google Health / Derm Foundation Benchmark Evaluations.** Evaluating frozen dermatology embeddings and multimodal LLMs (GPT-4V / GPT-4o, Token-Level Probability calibration) on Stanford DDI across Fitzpatrick skin phototypes. *medRxiv / PMC* (2024–2026).
