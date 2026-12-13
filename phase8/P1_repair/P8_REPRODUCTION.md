# 只读复核与本机回放

在项目目录执行。使用本机隔离 Python 3.11 CPU 环境，原始私有缓存、训练角色、回执与本地许可索引必须齐备。Git 公共材料仅提供模板、汇总和指纹，不能脱离私有数据复算。不要启用 Python -O。

```bash
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.runtime/clean-cpu-venv/bin/python
$p -B scripts/verify_phase6.py
$p -B scripts/verify_phase7_p1.py
$p -B scripts/verify_phase8.py
$p -B scripts/phase6_regression.py
$p -m uvicorn skinguard.phase8_replay:factory --factory --host 127.0.0.1 --port 8898
```

网页沿用原应用，启动 Phase 8 工厂后首页添加入口，/static/phase8.html 可查看汇总和本机脱敏动作。禁止对外部署。为保留历史哈希，没有改写旧 api.py、index.html。Chrome 验收用本机有 Playwright 的环境及 scripts/browser_phase8_smoke.py。

## 生成顺序与权限

1. phase8_gateway 只支持两种写死的无患者合成请求，回执已存在，不要重发。公共文档 GET 不计入推理调用。旧账本及历史核验入口独立保留。
2. phase8_prepare 从冻结 inner、bank、fit0–3 读取对应训练角色，使用 old 头与整链训练/验证预测。phase8_worker 在本地独立 GPU 上按文件前缀 0–7 消费私有 .jobs，各批保留指纹、耗时、token、原始结果、结束状态。当前 stop 文件禁止继续消费。生产目录不可清空。独立复跑需另建隔离副本，权重版本和参数见协议。只可重放哈希相同的已封存批次，异常停止再启动前核对未落盘批次。禁止网络发送本地任务文件。
3. phase8_core 的 probes、repair，phase8_tasks 的 t0、schedule(V1,T2,T3,reshuffle,V2,V3,V4,V5,V0,B)、correction_probe，phase8_images 按折、outer 各生成原始输入。phase8_retry 只对截断的病例任务追加紧凑格式重试。phase8_select 按内层汇总。先登记迭代与任务文件，汇总协议在选择结束、外折标签开启前写入。锁记录实际先后，不宣称所有 JSON 均早于探针。
4. corrections 按折分别具名和匿名。phase8_cards 按 0、1、2 三个阶段提交并等待各阶段完成。phase8_evidence 做技术审计。phase8_seal 生成完整无标签队列及哈希。其后 phase8_evaluate 单独读取标签。phase8_graph_audit 的补充内层规则复算不参与选型。phase8_report 只写汇总。phase8_freeze 记录最终停止点。
5. 只读验证检查原账本、输入指纹、原始回执、旧失败统计、内层汇总、候选和四折队列、分组和指标；另用独立排序与组件重采样核对 AP、AUROC 和条件区间。它不重新计费、训练、加载 GPU 或发起推理，也不能鉴定服务商实际权重。
