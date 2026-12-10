# SkinGuard 项目交接报告

供接手开发、复现实验或独立审阅的 agent 使用。项目根目录为 `/home/lijm2024/ysc/wq_ai_project/project`，当前分支为 `skinguard-phase2`，本报告对应的实现与实验快照为 `2ef0ed0`。

## 做到了什么

SkinGuard 是皮肤病灶照片的复核排序原型。冻结的 EfficientNet-B0 先做基础评分，再从初始阴性中选出最多 K 例进入额外人工复核队列。B 表示额外视觉模型的逻辑前向预算，第二模型 DINOv2 每次计 1，三视图稳定性探针每次计 3。实验统计原始假阴性有多少进入队列。

- **工作台。** FastAPI 网页和 SQLite 持久化支持开发批次、单步、暂停、续跑、证据查看和结果导出。PAD 支持人工 ROI 分支，保留原自动轨迹。正式实验可在封存后独立复算。[项目 README](README.md) · [两阶段浏览器验收](phase2/ui_acceptance/phase1_browser_regression.json) · [授权实测](phase2/ui_acceptance/browser_phase2_authorized.json)
- **第一阶段。** PAD-UFES-20 的 2,298 张原图归并为 1,891 个病例，涉及 1,373 名患者。使用患者与病灶编号组合定义病例，按关联组件分割数据，完成两个冻结编码器的分类头训练、校准、预算对照、消融和原始轨迹封存。[第一阶段数据与实验报告](agent_review_report.md)
- **第二阶段。** 补齐直接 DINO、融合、stacking 等强对照，完成低预算策略比较、真实校内 LLM 动作选择和本机 DDI 外部图像评估。网页可切换 PAD 与 DDI 的探索性结果。[第二阶段技术报告](phase2/AGENT_REVIEW_PHASE2.md) · [阶段二课程报告](report_phase2.md)

## 效果怎么样

| 实验 | 实测结果 | 当前判断 |
|---|---|---|
| PAD 内部测试，K=25，B=125 | 379 例中有 125 例初始阴性，含 15 例原始假阴性。基础排序捕获 4/15，固定策略与学习式策略捕获同一批 9/15，直接 DINO 和两种融合排序也各捕获 9/15。 | DINO 带来的增量最值得独立复验。学习式对基础排序的差为 +33.3 个百分点，条件 95% 区间为 [0.0, 66.7]，预注册 H1 仍为不确定。 |
| PAD 低预算，K=25，B=62 | 直接 DINO 捕获 7/15，固定分配和边界分配各捕获 6/15，开发集预选的高风险优先捕获 5/15。 | 本轮结果未支持 H3。 |
| PAD 真实 LLM，K=25，B=62 | DeepSeek 混合策略和同候选确定性对照均捕获 4/15，top-25 和实际观测到的工具证据相同。正式请求 21 次，19 次合法，连续 2 次限流后启用本地回退。 | 本轮结果未支持 H2，纯 LLM 的效果仍未知。 |
| DDI 外部探索，K=24，B=124 | 656 张均得到基础评分，124 张初始阴性中含 36 个原始假阴性。基础排序捕获 8/36，直接 DINO 捕获 13/36，等权融合捕获 12/36。冻结模型的敏感度和特异度从 PAD 的 91.02% 和 51.89% 降到 DDI 的 78.95% 和 18.14%。 | 跨数据集时基础模型性能下降。DINO 增加了复核队列捕获，分组结果仍需独立验证。 |

DDI 直接 DINO 相对基础排序，将三组的残余假阴性占组内恶性图像比例的极差从 16.3 降至 7.2 个百分点。I–II 组多剩 1 个假阴性，V–VI 组少剩 5 个。目前无法据此判定公平性改善。[PAD 对照表](phase2/results/metrics.csv) · [H2 明细](phase2/results/llm_h2.json) · [DDI 分组表](phase2/ddi/group_metrics.csv)

## 目前的问题

1. **样本量与验证独立性。** PAD 正式测试只有 15 个原始假阴性，而且已揭盲。DDI 有历史接触，缺可靠患者或病灶映射，结果限于描述性图像级分析。PAD 有 23 对跨划分近重复候选未达到筛查双阈值，人工核对仍待完成。[PAD 复算与筛查](phase2/audit/reproduction.json) · [DDI 迁移分析](phase2/ddi/transfer_failure_analysis.md)
2. **现有指标覆盖复核分流。** PAD 主点的基础疑恶 254 例加额外队列 25 例，合计复核负担为 279/379。尚未测量医生实际纠错、工作量变化或临床结局，知识卡也缺独立医学审核。[第一阶段报告](report.md) · [第二阶段复核](phase2/AGENT_REVIEW_PHASE2.md)
3. **真实 API 受限流影响。** 正式 H2 的 46 个策略决策中有 27 个回退或阻塞。所有真实 API 路径共享本地账本，归档时已使用 51/110 次请求，服务费用未知。授权外发范围仅为 PAD 去标识化的舍入数值，DDI 全程在本机处理。[请求账本汇总](phase2/llm/usage_totals.json)
4. **课程提交仍需补齐。** Linux CPU 环境已有验收，Windows 启动器待实机验证。第二阶段录屏为无旁白素材，课程提交前仍需成员录制旁白并确认贡献分工。[第二阶段验收](gates/phase2/G16/gate_report.json) · [本机录屏](phase2/video_phase2.mp4)

## 接手入口与 Git 留档

在项目根目录运行 `./start.sh`，打开 `http://127.0.0.1:8765`，选择 `REAL` 和 `Phase 2 · 探索性`。仅做本机回归时可用 `SKINGUARD_PHASE2_LOCK=phase2/experiment_lock.json ./start.sh`。有本机受保护轨迹与标签时，可用 `PYTHONPATH=src python scripts/verify_phase2.py` 复算封存结果。[启动和依赖](README.md) · [独立复算脚本](scripts/verify_phase2.py)

验收留档记录 65 项 Python 测试、第一阶段 16 个 Chrome 用例及第二阶段 15 个授权环境 Chrome 用例通过。封存复算覆盖第一阶段 95 条轨迹，以及第二阶段 111 条 PAD 本地、2 条授权 H2、11 条 DDI 轨迹。给其他 agent 转交时，可附经过筛选的复核 ZIP。原始医疗图像、凭证及 DDI 病例级数据留在本机。[第一阶段轨迹回执](results/experiment_receipts.json) · [第二阶段复算摘要](phase2/results/independent_verification.json) · [复核 ZIP](phase2/REVIEW_BUNDLE.zip)

| 提交 | 内容 |
|---|---|
| `32018ba` / `eae0a0b` | 第一阶段预注册锁与正式揭盲归档 |
| `186ab46` | 第二阶段本地 PAD 对照锁 |
| `683674d` | 真实试跑后冻结的 PAD H2 与本机 DDI 实验锁 |
| `065812b` | 第二阶段 DDI 和真实 H2 结果归档 |
| `2ef0ed0` | 网页验收、API 账本加固与第二阶段复核材料 |
