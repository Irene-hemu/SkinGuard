# P1 验收记录

|关卡|判定|证据与范围|
|---|---|---|
|G0|PASS_WITH_LIMITATIONS|p0_verification.txt 核验 87 项。P1_PROTOCOL_LOCK.json、P1_ROLES.json 固定 1512/590/81/117。训练导出外折标签翻转、角色冲突、遮蔽、私有字段、平局和旧账本测试通过。历史近重复候选仍待审。|
|G1|PASS_WITH_LIMITATIONS|P1_OBSERVATION_MANIFEST.csv、P1_CHANNELS.csv、P1_DATA_AUDIT.md。590 D 与 587 M 逐例核对，缺失三例，12 通道 ECDF 可复算，仅语义假设。|
|G2|PASS|P1_BASELINES.csv、P1_SELECTION_LOCK.json、P1_RANDOM.csv。四折 S00–S11，20 种子。数值选 S04/S04/S06/S05，独立策略选 S04/S04/S09/S05。B00–B23 沿用 P0 全表，重要历史队列独立重计。S10 与 A4 面板逐例重放。|
|G3|PASS_WITH_LIMITATIONS|P1_QUESTION_RESULTS.json、P1_RETRIEVAL_AUDIT.md。20/20 正向命中，10/10 控制拒绝，8/8 硬模态，全量返回引用均可本地定位。技术题含来源名，未审核开放医学准确性。|
|G4|PASS_WITH_LIMITATIONS|P1_AGENT_SCHEMA.json、P1_AGENT_RUNS.csv、P1_RANKING_SEAL.json。3540 个独立终判，5900 次本地生成，0 格式失败，0 回退，另有 2360 个诊断终判。A4/A5 实际规划、追问和停止于第三次调用，提前拒绝分支仅调度测试覆盖。|
|G5|PASS_WITH_LIMITATIONS|P1_PAIRWISE.csv、P1_MATCHED_COMPARISONS.csv、P1_K_CURVES.csv、P1_COSTS.csv、P1_CLASSIFICATION.csv、P1_SKIN_SUMMARY.csv、P1_FAILURE_ANALYSIS.md。评价完整。三个科学目标全部未达到，净 −22、−7、−21。仅为开发负结果。|
|G6|PASS|regression.txt 完整 153 项与 19 个子测试通过，0 失败，Starlette/AnyIO 一个弃用警告。沿用 P0 的 10ms 轮询回归入口。Chrome 验证折 0/3、S10、文献及非法排名。独立只读命令和最终哈希见交接、P1_FROZEN.json 与 verification.txt。|

结论为 P1_COMPLETE_DEVELOPMENT_NEGATIVE_OR_INCONCLUSIVE。技术通过不代表达到研究目标。四轮探索结束，不替换现有分流，不进入下一阶段。
