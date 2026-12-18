# 复算说明

在本分支仓库根目录运行。私有数据放在相邻的 ../Data/ddi_data 和 ../Data/PAD-UFES-20，后者需 metadata.csv 及 images/imgs_part_1.zip 至 imgs_part_3.zip。保留 ../期末项目/project/src/knowledge_lab_20261217/contrasts.psv，SHA256 为 0a0b932d21156212d92940287dac580982b5cd401bb09fef72dca79703ebe234。影像、病种映射、逐例输出、模型与回执仅留本机。

基础环境见 [回放记录](../../docs/replay_preflight.md)，另需 timm 1.0.24。使用历史回放的 .runtime/replay/v1/dmy.npz 和 joint/values.json，前者 SHA256 为 93a9f9bba0b3f083bfa449e06ebac4eade8e5881e4bd9ba6d228d3718859de93，后者为 83828de60a0d3a6e94b8ba992af3b6b50fc4fafe928342753fe402ca507a1e5d。历史 VLM 采集与核验见[联合实验](../replay/joint/README.md)。重新调用网关可能得到不同的分数。严格分组实验无需这些 VLM 回执。BiomedCLIP 使用 microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 的 open_clip_pytorch_model.bin，放到 .runtime/biomed.bin，SHA256 为 52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be。

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=6 .runtime/env/bin/python scripts/v6_images.py
bash scripts/replay_local.sh scripts.v6_strict
bash scripts/replay_local.sh scripts.v6_loop
bash scripts/replay_local.sh scripts.v6_increment
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 ~/miniconda3/envs/vlm/bin/python scripts/v6_text.py
bash scripts/replay_local.sh scripts.v6_route
```

文字推理使用独立 vlm 环境 transformers 5.8.0 和脚本指定的本地 Qwen3.5-9B 快照，BF16，每批 4 例共 20 个输入。重复执行按消息指纹续跑，独立重采请用全新工作树。GPU 编号可按机器调整。回放脚本把中间结果放在 .runtime，下游只发布 reports/v6 中的汇总。固定种子 42，按图像而非患者划分。旧数据已多次使用，结果用于开发，不作临床外推。

另在期末包保持原目录结构时运行 `python -B scripts/v6_receipts.py`，核对 HTML 的三份原始回执。此项不参与训练。
