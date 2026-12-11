# SkinGuard 第三阶段交接报告

工作分支为 `skinguard-phase3`。父阶段交接提交为 `2f4643a`，实验工作台和封存成果提交为 `a4b04f9`。这是一项课程研究，关注如何在额外视觉检查预算有限时，从基础模型判为阴性的临床照片病例中找回更多漏检病例。

## 1. 计划解决了什么

- **H2 的通信混杂得到部分缓解。** 校内 `deepseek-pro` 实测支持 SSE。正式复跑有 27 个合法流式决策，全部进入真实视觉工具，混合回退为零。同一决策在一次冷却重试后再次收到 429，正式轨迹停在 31/62 预算，纯 LLM 的完整效果仍未知。
- **H3 能区分分配机制与风险头差异。** 历史 DINO 单工具分配已复算，新增全局候选实验让四种本地策略在同一规则下决定病例和工具。K=25、B=62 时，开发集预选的固定策略捕获 5/15，低于历史仅 DINO 的固定分配 6/15 和独立直接 DINO 排序 7/15。实测没有显示扩大工具箱能提高捕获。
- **H5 已有可运行观测链和消融工程对照。** MONET 确实产生了图像概念相似度，医学检索来自官方 StatPearls 的本地皮肤科子集。3 个 PAD 开发病例的 A/B 检查使用相同的概念和 DINO，额外阅读资料没有改变队列排序，这是固定动作下的工程结果。正式 H5 仍需验证概念和文献适用性后开展。
- **域偏移和肤色公平性仍待独立验证。** 本阶段没有扩展 DDI 的远程用途。历史 DDI 的 AUROC 0.518、特异度 18.14% 和组间负担仍有效，本轮没有产生新的 DDI 增益证据。

## 2. 数据、锁和科研口径

- PAD 正式内部测试为 379 例、167 例恶性。冻结 EfficientNet-B0 基础分类器固定初始阴性 125 例，其中 15 例为原始 FN。主点 K=25、B=62，补充 B=0、31、125。B 为逻辑视觉前向次数，DINO、MONET 各计 1，稳定性探针计 3。缓存只降低物理成本。
- PAD 已揭盲，因此新全局分配只支持回顾性探索。H2 复跑沿用冻结分数、旧病例内候选和旧 prompt，后端仍按原风险头排序。H3 预选主本地比较器使用原 `policy_validation` 开发划分。
- P3-0 回验 95 条原版封存轨迹和 Phase 2 的 111 条本地 PAD、2 条正式 H2、11 条 DDI 轨迹。历史 H2 的 top-K 和已观察工具集合仍完全相同。独立 Phase 3 脚本按相同初始 FN 集重算 197 条新增本地封存轨迹。病例级轨迹位于 `.runtime/phase3/`。
- Phase 3 的本地对照、真实流式 H2、医学开发检查使用三个独立锁。全局 110 次请求来自 Phase 2 的唯一账本，历史记录计入。Phase 3 结束后共用 85 次，账面最多剩 25 次。服务端配额及重置窗口未核实。 [本地锁](experiment_lock.json) · [H2 流式锁](llm/stream_lock.json) · [医学开发锁](medical_development_lock.json) · [授权记录](llm/authorization.md)

## 3. 真实校内流式调用与 H2

真实 PAD 开发 smoke 返回 HTTP 200 和 `text/event-stream`。25 个有效 SSE 事件，首内容约 230 ms，总延迟 477 ms。返回完整合法 JSON，随后读取真实 DINO 缓存观测，逻辑成本 1，新增物理前向 0。此前一道纯合成直接请求收到 429，另一条最初发起的合成请求在本地中止且结果未知，两条均计费到账本。

| H2 正式复验 | 观测 |
|---|---:|
| 网络尝试 | 30 |
| HTTP 200 完整合法响应 | 27 |
| HTTP 429 | 3 |
| 使用的视觉预算 | 31/62 |
| 实际完成 DINO / 稳定性 | 25 / 2 |
| 回退动作 | 0 |
| 成功流首内容延迟中位数 | 211 ms |
| 费用与 token | 未知 |
| 完整 Shortlist-fixed 的 FN 捕获 | 4/15 |
| 完整纯 LLM 的 FN 捕获、top-K 重合、区间 | 未计算 |

局部 429 后有一次按退避成功继续。随后另一个决策连续两次 429，达到预注册的单步重试限制。响应无 `Retry-After`，使用持久化退避。网关没有返回可识别的硬额度错误。发送使用全局单 in-flight 和已有账本，CLI 对暂时冷却保持原候选与检查点。正式试验仅发送 PAD 去标识、两位小数、已观测的单病例数值。概念、文献、原图、病理、肤色、病例标识和 DDI 均未发送。

工程测试覆盖分片 UTF-8、完整度、错误 JSON、断流、取消、跨工作者锁、重启及账户上限。隐藏推理被忽略，部分 JSON 不触发动作。H2 正式运行只得到通信与过程证据，缺少策略完整率和终点评价。旧 H2 的 4/15 对 4/15 仍保留。 [真实 smoke](llm/stream_smoke.json) · [正式流式结果](results/h2_stream.json) · [P3-1](gates/P3-1/gate_report.json)

## 4. H3 本地分配和全局候选

历史 H3 的所有分配组共用 DINO 和既有掩码风险头。全局工具箱有 DINO 与稳定性探针。每轮从边界附近、高风险和固定顺序各取最多两例，构造最多 12 个可执行病例工具对。候选不读取未观测工具结果、未来风险或真值。不同策略选择不同病例和工具后，各自状态会形成下一轮候选。随机组为预锁 20 种子均值。

| 口径／策略 | B=0 | B=31 | B=62 | B=125 |
|---|---:|---:|---:|---:|
| 历史 Fixed-first | 2 | 4 | 6 | 9 |
| 历史 Boundary | 2 | 4 | 6 | 9 |
| 历史 High-risk | 2 | 3 | 5 | 9 |
| 历史 Random，均值 | 2 | 3.75 | 5.65 | 9 |
| 全局 Fixed-first | 2 | 4 | 5 | 4 |
| 全局 Boundary | 2 | 4 | 4 | 7 |
| 全局 High-risk | 2 | 2 | 3 | 4 |
| 全局 Random，均值 | 2 | 3.90 | 4.10 | 5.10 |
| 基础概率排序 | 4 | 4 | 4 | 4 |
| 直接 DINO 排序 | 4 | 6 | 7 | 9 |
| 两模型均值排序 | 4 | 5 | 6 | 9 |

所有格子的分母为 15 个固定原始 FN。B=0 时，沿用风险头的分配组仍使用无工具掩码的风险头，所以与单独的基础概率排序有 2 对 4 的差异。直接 DINO、两模型均值使用不同排序机制，单独作为参照。全局 Fixed-first 在 B=62 使用 17 次 DINO 和 15 次稳定性工具，耗尽 62 个逻辑预算。全局 Boundary 为 38 次 DINO 加 8 次稳定性工具。全局 Boundary 对全局 Fixed-first 的条件配对 95% 区间为 −31.25 至 +12.5 个百分点，使用 2,200 次患者组件重采样，条件于冻结轨迹。固定策略在 B=125 的下降表明更多工具可能改变排序并挤占较强 DINO 的预算。

新的全局匹配框架已运行本地固定、边界、高风险和随机策略。另用两个完全合成的病例、三组候选对和三个真实本地文献来源实现全局动作协议。mock SSE 完整执行合成工具，真实校园验证只送出合成数值与证据类别/编号，返回 429，未提交动作。 [合成全局 smoke](llm/synthetic_global.json) 真实全局 LLM 需合法的多病例组合上下文，目前没有该权限。本轮也没有拟合 VOI/PanDerm。 [H3 原始聚合](results/h3_local.json) · [预算表](results/h3_budget_summary.csv) · [预算曲线](figures/h3_budget_capture.png)

## 5. 真实 MedRAG 检索

采用官方 NCBI Bookshelf StatPearls 快照。归档为 2,068,996,965 字节，匹配官方目录后筛选临床皮肤科标题和章节。最终索引称为 `MedRAG_derm_subset`，共有 **176 个章节、1,694 个片段**。检索接口使用与 MedRAG 兼容的独立 SQLite FTS5 BM25 适配器。索引约 2.07 MB，构建 26.2 秒，峰值约 71 MiB。已记录上游代码提交、TOC 与归档 SHA、许可及筛选规则。StatPearls 为 CC BY-NC-ND 4.0，本地研究使用，复核包排除语料、片段和索引。

开发题 30 道。20/20 正向题返回候选证据和标题锚点，96/96 返回条目有官方目录来源；10/10 公开链接抽查匹配章节名和章节锚点；5 条无关题、5 条不适用图像类型题均被降级。检索相关性与临床照片适用性还没有两位组员交叉审核。自动标题匹配不能替代语义审核。 [语料清单](medrag/manifest.json) · [开发检索结果](medrag/development_benchmark.json) · [开发评审题](medrag/development_questions.json) · [官方 MedRAG](https://github.com/gzxiong/MedRAG) · [官方 StatPearls 说明](https://huggingface.co/datasets/MedRAG/statpearls)

## 6. MONET 和 H5

固定官方 MONET 权重，总文件约 1.71 GB，图像与文字 embedding 均为 768 维。官方前向与实现的余弦相似度最大误差约 `5.96e-08`，同图重跑 embedding 最大差为 0。48/48 张真实 PAD 开发临床照片均提取了 12 项候选，相似度冷缓存推理中位约 0.41 秒，热重放 48 次缓存命中。候选包括鳞屑、结痂、糜烂、溃疡、红斑、色素、斑块、丘疹、裂隙、不对称、边界不规则和颜色变化。

两份独立盲标表已在本机生成，0 份已完成。不具备每概念至少 5 正/5 负、AUROC≥0.65 等工程证据。所有概念状态为 unknown，相似度作为显示和人工选择检索主题的参考。没有概念进入风险头，没有自动 ROI 触发。

真实开发检查预定 3 个主题，使用实际 MONET 观测、固定通用检索及真实 DINO 观测。检索臂 3/3 成功，共 15 条可定位候选证据。两臂各 6 个逻辑视觉成本，各 6 个缓存命中，0 次远程请求。DINO 令 3 个单例工作台排名变化。RAG 访问开关引起的 top-K 差异为 0/3，设计上共用后续 DINO 和同一分数映射，因此这个数字仅验证后端让一般知识与病例风险保持隔离。医学理由、检索增益和 LLM 决策增益仍待真实匹配实验，正式 E0–E6 状态单独登记。 [概念注册表](monet/concept_registry.json) · [48 例开发聚合](monet/development_inference.json) · [观测闭环](results/h5_development.json) · [H5 对照矩阵](policies/h5_matrix.json) · [官方 MONET](https://github.com/suinleelab/MONET)

## 7. 启动、人工检查和复算

从项目根目录运行 `./start.sh`，浏览器打开 `http://127.0.0.1:8765`。准备中心显示医学索引、模型和校内 API 用量，可重建或取消重建本地医学索引。工作台选择 **Phase 3 · 本地医学证据**，支持 REAL PAD 开发或 DEMO。创建批次后启动再暂停，选择尚未进行 DINO 的初始阴性病例并保留至少 2 个视觉预算，选择医学主题并新建本地证据检查分支。分支结果可刷新恢复，文献支持打开原 NCBI 页面。排除 MONET 观测会使依赖文献失效，保留已消耗预算和父轨迹。实验页提供 H2 进度、H3 表及聚合 JSON 下载。真实 H2 的正式运行使用 CLI，网页显示账本活动和聚合实验状态。网页尚无真实全局 LLM 或真实医学 LLM 可启动项。

```bash
export PYTHONPATH=src
.runtime/clean-cpu-venv/bin/python scripts/verify_experiment.py
.runtime/clean-cpu-venv/bin/python scripts/verify_phase2.py
.runtime/clean-cpu-venv/bin/python scripts/verify_phase3.py
.runtime/clean-cpu-venv/bin/python -m pytest -q
.runtime/clean-cpu-venv/bin/python scripts/phase3_medical_development.py
.runtime/clean-cpu-venv/bin/python scripts/phase3_medrag.py benchmark
```

`verify_phase3.py` 使用现有本地账本和已封存轨迹，不发真实请求。P3-7 验收包含 94 项 Python 测试及 19 个 subtests、8 条新浏览器流程、16 条第一阶段和 13 条第二阶段本地浏览器回归。Windows 未执行。截图账本用量为拍摄时快照，后来补测使用了 1 次。 [准备中心](ui_acceptance/preparation.png) · [实验页](ui_acceptance/results.png) · [浏览器验收](ui_acceptance/browser.json)

## 8. 留存状态和科研下一步

P3-0 和 P3-1 的工程门槛通过。P3-2、P3-3 和 P3-4 等待组员评审及真实医学策略。P3-5 的本地对照已完成，正式 H2 未完整，真实全局 LLM 尚未执行。P3-6 的正式 H5 阻断。P3-7 交付了工作台、回归、独立复算和脱敏复核包，真实医学 LLM、网页发起正式 H2，以及真实全局策略仍待实现或授权。

后续开展正式 H5 前，先完成现成盲标表和开发检索题的独立评审。若医学概念能够达到启用阈值，再锁定自动疑点触发及 matched E2/E4/E5 对照。另行核实网关 RPM/TPM 和固定评估窗口，避免用流式成功率替代模型效果。任何新增真实多病例摘要或医学概念与检索内容的远程使用都需单独授权。课程组贡献、汇报口播和任何研究目标变动的教师确认仍由组员补齐。
