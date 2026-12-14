# SkinGuard Phase 10 多模态视觉审计与公平性评测设计规范（Round 2 + SoftGate）

## 一、设计背景与核心目标

Phase 7–9 在 PAD-UFES-20 上证实：纯文本离散打分（0–100 或 0–20）会产生严重同分扎堆与排序退化，并因不看原图或位置偏置在主动复核中出现净下降；仅用本地 9B 模型读取连续 `logprobs` 虽缓解同分（Phase 9 `V04` 捕获 46/81），但仍受 BF16 量化与深肤色样本不足（FIT V–VI 仅 10 例）限制。

Phase 10 转向病理活检确认、覆盖 Fitzpatrick I–VI 的 DDI 外部数据集（剔除 5 条重复/冲突记录后共 651 例），在 Round 1 验证了 `Qwen-3.8` 连续对称 `logprobs` 并暴露了零样本 VLM 在深肤色组的判别失效后，Round 2 完整落地纯训练集堆叠、多模态对比式病例检索（`CaseRAG`）、无泄漏视觉肤色估计、经验贝叶斯 `FairCal` 校准、连续单调 `p_dark` 软门控（`SoftGate_pDark`）与工具能力画像引导的 Top-18 复核简报（`grounded_brief_v3`）。

## 二、Mirror Mode 审查与六项硬护栏

1. **只读数据隔离与分层零泄漏**：`ddi_metadata.csv`（656 行）剔除 `DDI_ID` 为 `291, 292, 293, 297, 546` 后得 651 例干净清单；固定种子 `SEED=42` 分层划分 **90 例盲测集**（`test-90`，`12`/`34`/`56` 各 30 例，恶性 7/9/7）与 **561 例独立训练与检索池**（`train_561`），并从 `train_561` 确定性分层抽取 **45 例校准子集**（`cal-45`，每组 5 恶 10 良）。`test-90` 的标签与真实 `skin_tone` 严禁参与特征筛选、检索、融合拟合、门控搜索与阈值校准。
2. **多模态安全预处理与白底合成**：`skinguard.vlm_audit.preprocess_image` 执行 EXIF 转正并剥离元数据、RGBA/透明通道合成纯白底转 RGB（消除 DDI 深肤色组 57.5% PNG 带透明通道的通道混杂）、可选相对裁剪（病灶臂 `[0.08, 0.08, 0.92, 0.92]`）、LANCZOS 等比例缩放及 JPEG 编码（查询图 `max_side=512, quality=95`，参考图 `max_side=384, quality=90`）。
3. **肤色零输入护栏与无泄漏肤色估计**：恶性分类器与融合头绝不输入真值 `skin_tone`、`auto_ITA` 或 `vlm_skin_tone`。`VisionSkinToneEstimator` 仅基于 `train_561` 的 `[norm(vit_tta), norm(resnet_tta), ita_deg/50.0]` 训练三分类逻辑回归（5 折 OOF Macro-F1 选 `C=0.005`），输出离散预测 `est_skin_tone` 及连续深肤色概率 `p_dark = P(FST 56 | image)`。
4. **对称 `top_logprobs` 连续信号与对比式病例检索（CaseRAG）**：`vlm_caserag_logodds_score` 仅从 `train_561` 检索 4 张参考图（`contrastive_2m2b`：相似度最高的 2 恶 + 2 良交替排列，附训练集活检标签、病种与肤色；并强制 `assert query_id not in retrieved_ids`），连同目标图与临床提示送入 `Qwen-3.8` 做 A/B 互换双向 `top_logprobs` 差值，合并 `{"A"," A"}` 与 `{"B"," B"}` 概率，显式审计 `censored` 与 `abstain`。
5. **纯训练集堆叠、`cal-45` 软门控融合拟合与经验贝叶斯 `FairCal`**：
   - `fit_vision_head`（`C` 网格下延至 `0.0005`）与 `Numeric_Stack`（4 路 OOF logits）及 `Numeric_Stack_kNN`（`k=4` 余弦核加权留一法）全部仅在 `train_561` 拟合；
   - 固定权重融合（`Fusion_Num_VLM`）与连续单调软门控（`Fusion_SoftGate_pDark`：`alpha = softgate_alpha(p_dark, a0, gamma) = clip(a0 + gamma * p_dark, 0.05, 0.90)`，`s_raw = (1 - alpha) * z_num + alpha * z_vlm`）均严格在 `cal-45` 5 折 OOF 上按 `log_loss` 选优（锁出 `a0=0.50, gamma=0.45`）；
   - `FairCal` 群体公平校准以 `train_561` OOF 的组内良性 80% 分位数偏移为低方差先验，结合 `cal-45` 收缩后的 VLM 组内偏移合成为 `eb_deltas` / `sg_deltas`，测试时仅按预测肤色 `est_skin_tone` 减去对应偏移；
   - `Selective_VLM_UncertainOrDark` 仅当 `est_skin_tone == "56"` 或 `|p_num - 0.5| <= u_thresh`（阈值取 `train_561` OOF 最不确定 30% 分位）时才触发 `VLM_CaseRAG`。
6. **工具能力画像与 Top-K 解释解耦**：基于 `train_561` OOF 与 `cal-45` 离线汇总 `tool_capability_profile`，与当前样本 `p_dark`、`alpha_vlm` 一同传入 `vlm_grounded_brief`（`PROMPT_VER_BRIEF = "grounded_brief_v3"`），仅对排序前 18 例生成结构化 JSON 复核简报与深肤色边界冲突提醒，绝不改写任何排序分数。

## 三、核心模块与可复现命令

- 核心库：`src/skinguard/vlm_audit.py`
- 评测脚本：`scripts/phase10_ddi_benchmark.py`
- 离线单测：`tests/test_vlm_audit.py`

```powershell
# 1. 运行全量离线单元测试
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" -m pytest tests -q --basetemp=.runtime/pytest_tmp

# 2. 仅运行 train_561 + cal-45 校准诊断（不触及 test-90）
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" scripts/phase10_ddi_benchmark.py --cal-only --rag-mode contrastive_2m2b

# 3. 锁定参数运行完整 90 例盲测 Benchmark
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" scripts/phase10_ddi_benchmark.py --rag-mode contrastive_2m2b

# 4. 运行全量 651 例 5 折分层交叉验证（严格零泄漏，约 1302 次 VLM 调用，支持断点续跑）
$env:PYTHONPATH="src"; & "E:\anaconda\envs\medsam2\python.exe" scripts/phase10_ddi_benchmark.py --eval-mode cv5_all651 --rag-mode contrastive_2m2b
```

### 全量 651 例 5 折零泄漏规范 (`--eval-mode cv5_all651`)
- 按 `skin_tone × malignant` 对全部 651 例干净 DDI 数据做 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`；
- 第一阶段：每折仅用 ~521 例 `fold_train` 拟合视觉基线、`Numeric_Stack`、`Numeric_Stack_kNN`（`k=4`）与 `VisionSkinToneEstimator`，再从 `fold_train` 检索 `contrastive_2m2b` 参考图对 ~130 例 `fold_test` 调用 `vlm_caserag_logodds_score`（强制断言 `query_id not in retrieved_ids`，限流退避 `sleep_s=2.2` 且实时落盘 `cache.jsonl`）；
- 第二阶段：同一 5 折划分下，每折仅用另外 4 折 OOF 分数拟合 Platt 1D 校准、`Fusion_Num_VLM`、`Fusion_SoftGate_pDark`（锁定 `a0=0.50, gamma=0.45`）及 `FairCal` 组偏移（`est_skin_tone` 良性 80% 分位数），输出 `phase10/cv5_651_{summary.csv,skin_tone_breakdown.csv,predictions.csv,diagnostics.json,comparison.png}`。
