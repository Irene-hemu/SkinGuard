# 复核与本地回放

在 SkinGuard 项目根目录，使用获准工作站的原始私有缓存、冻结权重与本地文献索引。公开仓库只有代码、协议和聚合表。不要启用 Python -O。命令无需外部连接。历史授权不随仓库转移。

```bash
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.runtime/clean-cpu-venv/bin/python
$p -B scripts/verify_phase6.py
$p -B scripts/verify_phase7_p1.py
$p -B scripts/verify_phase8.py
$p -B scripts/verify_phase9.py
$p -B scripts/phase6_regression.py
$p -m uvicorn skinguard.phase9_replay:factory --factory --host 127.0.0.1 --port 8899
```

浏览器访问本机 http://127.0.0.1:8899/phase9 查看七行汇总。入口直接使用专用路径以保持历史源码哈希。禁止对外部署。独立核验读取已存原始 logits 和私有队列，复算 A/B 方向、组件、折内拟合、选择、完整排序、指标和成本。核验不重做 GPU 推理，不重发请求。私有目录为 .runtime/phase9_final_rescue，包含图片、临时映射、训练分数、原始批记录和捕获集合。P9_FROZEN 的私有摘要覆盖 JSON、GPU 批次和时间凭据，图像由 images.json 逐张校验。日志与临时页面不进入私有摘要。

## 已执行的生产顺序，仅作溯源

1. P9_DEADLINE 独占创建，phase9_core 比对四分片及模板并写协议。phase9_prepare 导出组件、核对历史 I2、封存代表图、面板和窗口。
2. phase9_oof 在 CPU 复用冻结嵌入和本地 MONET，phase9_refs 拟合训练行的上游参照。独立的 phase9_gpu 在本机 vlm Python 3.10 环境分别指定 CUDA_VISIBLE_DEVICES 为 0、1、2、3，禁用网络与遥测，直接读取两候选。批次执行前写 started，异常禁止静默重发。phase9_signal 汇总原始候选及技术门。
3. phase9_select 从 fit0–3 和合法 OOF 拟合并写主锁。phase9_seal 保留主锁并追加次要臂。phase9_evaluate 验证所有队列哈希后才汇总外折结果。phase9_audit 重放早期证据及核对成本。phase9_freeze 仅执行一次，最终核验由 verify_phase9 完成。冻结生产目录不可重置或追加实验。
4. P9_INNER 的行是内层池和候选参数，selected 表示各外折训练内入选。P9_FUSION 的 V06、V07 仅对应 V04，其余方案后缀 noV、wrong 各自匹配。G02 后缀 0–19 对应 20261213 加序号。P9_COSTS 的外折视觉子集已计入 GPU 行，勿重复相加。四卡并行的 worker 秒数包含各自装载时间。CPU deep.time 含上游训练和 MONET 补算，未分拆轻量 CPU 报表或所有辅助拟合的独立耗时。
