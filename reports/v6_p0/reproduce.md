# P0 复算

在实验分支根目录执行。基础提交 cf6260d4a83a31ed513a27c1931da75c1a439a6b。先按 [V6 环境和输入](../v6/reproduce.md) 准备同版私有数据、期末包、历史缓存、.runtime/v6_images.npz、v6_strict.csv、v6_edits.json 和 v6_text.jsonl。已有完整本机环境可直接执行下列命令。使用 Python 3.10.19，scikit-learn 1.7.2，其他版本与输入哈希见 manifest.json。模型在本机 Hugging Face 快照 Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a，transformers 5.8.0，BF16，全程离线。保留同目录结构。所有逐例文件仅限本机。

```bash
umask 077
bash scripts/replay_local.sh unittest discover -s tests -p test_v6_p0.py
bash scripts/replay_local.sh scripts.v6_p0_prepare
bash scripts/replay_local.sh scripts.v6_p0_verify --default
bash scripts/v6_p0_collect.sh
bash scripts/replay_local.sh scripts.v6_p0_stats
bash scripts/replay_local.sh scripts.v6_p0_verify
sha256sum reports/v6_p0/*.{csv,png} .runtime/v6_p0/{predictions,trace,examples}.csv > .runtime/v6_p0/checksums
bash scripts/replay_local.sh scripts.v6_p0_stats
sha256sum -c .runtime/v6_p0/checksums
```

采集脚本先做每折 4 例冒烟与读取检查，再用 GPU 1、2、4 分片。按机器调整编号。中断后重跑同一命令，脚本只请求缺少的方向。冷复算有现成 inputs.json、banks.json、frozen.csv 和 receipts 时可从 stats 开始。若快照、提示、图片、顺序或输入变动，先在新工作树独立采集，禁止混用。重新推理受硬件和批次影响，耗时必然变化。复算一致性以相同冻结回执为准。

本机 .runtime/v6_p0 下的 banks 保存每折 F/C/D/E ID，inputs 保存顺序与哈希，receipts 保存每方向 A/B logits、提示哈希与失败信息，frozen 保存后续评分输入，predictions 与 trace 通过 id、fold、arm 关联，examples 只在本机列出每个对比按 ID 排序的首个纠正和改错例。命名中 C 作数据分区时为校准集，作实验组时为单独加入 V。fold 从 0 开始。对照组 A 均指 A-rebuilt。

若要恢复原版全量验证，需原训练者提供与期末包同版的完整 F/C/D/E 清单、头部参数、知识卡与五档审计回执、原始补查评分器及输入。可先用 `python -B scripts/v6_receipts.py` 核对三份回执。可用 `cd ../期末项目/project/src/film6 && python -B -c "import station6; station6.results()"` 检查原始汇总依赖。演示服务器只覆盖演示流程，不能生成缺失的全量训练资产。
