# SkinGuard Phase 7 / P1 交接

**P1_COMPLETE_DEVELOPMENT_NEGATIVE_OR_INCONCLUSIVE**

本轮完成了全观察条件下的开发比较。结果不支持让当前知识增强 Agent 接管排序。保留 P0，停止本轮，不进入 P2/P3。

|固定 K=117|捕获 / 81|解释|
|---|---:|---|
|原 F / B06 / B19 / old Feedback|22 / 38 / 39 / 41|额外视觉 0 / 295 / 295 / 295|
|B24 / B25 / B26|36 / 44 / 40|额外视觉 590 / 587 / 1177|
|S_visual* / S_nonLLM*|41 / 41|内层逐折选择，两队列不同|
|A0 / A1 / A2 / A3|23 / 23 / 20 / 21|匿名、语义、固定检索、通用对照|
|A4 / A5 / S10|19 / 26 / 40|自主检索、遮蔽、同面板非 LLM 决策|

全观察提供更多输入，但没有自动提高捕获。S04 全 M 是外折描述性最高值，正式比较仍用内层锁定的策略。A4 捕获 23.46%，人工复核命中 19/117，剩余 FN 62。按冻结初筛和额外队列计算覆盖 604/666，分流 1039/1512。这里只衡量人工复核机会，没有医生纠错数据。

|A4 减参照|新增 / 丢失|净 FN|差值 pp|条件 95% 区间 pp|目标|
|---|---:|---:|---:|---:|---|
|S_nonLLM*|8 / 30|−22|−27.16|[−41.10, −13.16]|至少 +5 FN，未达|
|A5|2 / 9|−7|−8.64|[−16.67, −1.20]|至少 +5 FN，未达|
|S10|9 / 30|−21|−25.93|[−40.48, −11.59]|至少 +3 FN，未达|

当前模型在固定检索、独立自主检索和同面板决策比较中均未显示优势。541 例同为 20 分，550 例重复追问，未观察到提前停止。主要限制见 P1_FAILURE_ANALYSIS.md。模型限于本机单个 Qwen 版本、单种子和受约束理由，不能推断所有 LLM 或知识检索都无效。四折内按初筛阴性连接组件配对抽样 2200 次，百分位区间条件于固定模型与队列，未包含重训练、选择、LLM 采样，不做多重比较校正。开发集已多次接触，非独立临床证据。

主任务从有限视觉动作选择改为全观察后排序。每个新臂收取 1177 个逻辑观察，约 832.71 秒历史 CPU 估算，另计推理与检索。A4 本地 1770 次，六臂 5900 次，无远程推理。授权允许调用 API，本地已足够。网页入口为工作台侧栏「P1 · 全观察回放」，仅本地封存结果，按折和排名展示信号、证据、受限理由、成本和队列对照。没有发布原始图像、文献正文、权重或私有轨迹。

## 复算

从项目 project 目录执行。需要原机私有缓存和 P1 回执。先做只读核验，检查任何不匹配；无须加载语言模型。

```bash
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.runtime/clean-cpu-venv/bin/python
$p -B scripts/verify_phase6.py
$p -B scripts/verify_phase7_p1.py
$p -B scripts/phase6_regression.py
```

完整复算入口如下。seal 和 table 对已存在文件逐项比对，缺件时会写入。先运行拆分、检索和内层融合，再核验私有逐轮回执、生成已封存队列和聚合。禁止在原目录覆盖不同指纹。

```bash
for stage in common roles rag baselines lock seal evaluate summary; do
  "$p" -B "scripts/phase7_${stage}.py" || exit 1
done
```

GPU 续跑仅适用于相同权重、版本、锁及私有目录，先核对 weights.sha256。设置 P1_MODEL 为本地模型目录，使用以下环境。原始合成探针先于 phase7_lock，已封存时勿重复生成带计时的探针。主臂在 lock 和 seal 之间执行，回执完整时应直接只读核验。

```bash
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_HOST_IP=127.0.0.1 CUDA_VISIBLE_DEVICES=7
v=$HOME/miniconda3/envs/vlm/bin/python
(cd "$P1_MODEL" && sha256sum -c -) < reports/phase7_p1/weights.sha256
timeout 17000 "$v" scripts/phase7_run.py main
timeout 3000 "$v" scripts/phase7_diagnostics.py
PYTHONPATH=src:scripts:.runtime/browser-tools "$v" scripts/browser_phase7_smoke.py
```

P1_PROTOCOL_LOCK.json 记录初始登记，P1_AGENT_SCHEMA.json 锁定正式生成代码、提示和基线，P1_RANKING_SEAL.json 在评价前固定排名，P1_FROZEN.json 锁定最终文件。完整复算依赖私有数据，公开聚合不足以重建个案。
