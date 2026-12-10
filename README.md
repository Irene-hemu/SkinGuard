# SkinGuard

BME1322 人工智能课程研究原型。在固定基础预测后，以额外逐图推理预算审计初始阴性，只把有限的 K 个病例送入额外复核队列。基础疑恶、无法自动评估与初始阴性分列。

## 本机启动

在本目录运行 `./start.sh`，打开浏览器访问 `http://127.0.0.1:8765`。启动器优先使用项目虚拟环境，也支持 `SKINGUARD_PYTHON` 指定解释器。在本集群可复用已经验证的 `unix` Python 环境。Windows 提供 `启动_SkinGuard.bat`，需先准备相同依赖的解释器。

- **DEMO** 从工作台创建批次，支持单步、暂停、分支、续跑、封存和导出，可体验显式标记的合成故障。
- **REAL** 在准备中心依次完成数据审计、患者划分、提取特征、训练分类头、校准、生成基础预测和风险拟合。已有产物时可直接创建 PAD 开发批次。使用至少一项工具后可打开病例证据及原图/模型预处理预览。
- 设置页保存额外复核比例和推理倍数。原始 PAD 位于同级 `Data/PAD-UFES-20`。真实校内 API 和 DDI 当前关闭。知识库仅提供带来源的一般知识解释。

本机正式实验使用 `results/experiment_lock.json`。评估摘要见 `report.md`，预算表见 `results/budget_metrics.csv`。正式测试通过独立 CLI 从封存输出评估，网页的 REAL 操作使用开发批次。复用相同数据及权重时先生成全部准备产物，再在新的结果目录进行独立复现。

## 本地缓存与复现

`.runtime` 保存工作状态、权重、数据划分、真值和模型头。原始三个 ZIP 分卷按需读取。公开权重地址和哈希见 `gates/P3/gate_report.json` 及下表。DINOv2 从官方代码仓库固定 revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8` 加载到 `.runtime/weights/dinov2/`。

| 权重文件 | 来源 |
|---|---|
| `efficientnet_b0_rwightman-7f5810bc.pth` | [TorchVision](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth) |
| `dinov2_vits14_pretrain.pth` | [Meta AI](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) |

测试命令为 `python -m pytest tests -q`。浏览器验收脚本见 `scripts/browser_smoke.py`，使用本地 Chrome 和 Playwright，复制模型产物后运行。

## 验收证据

- `gates/P7/gate_report.json` 记录 16 个 Chrome 用例，包括 REAL 模型单步与人工 ROI 分支。DEMO 截图随仓库保留。
- `video.mp4` 是本机保留的 34 秒 1920×1080 REAL 工作台录像素材，提交版待加入成员人声。
- 在现有训练目录运行 `PYTHONPATH=src python scripts/verify_experiment.py`，可重验 95 份本地封存轨迹及主指标。原始正式运行的科研代码和锁定配方保存在提交 `32018ba`，封存轨迹与隔离真值位于忽略目录。

在全新 Linux x86-64 环境，可以用 Python 3.11 创建 `.venv` 并安装 `requirements-cpu.lock`。这套依赖已实测通过 47 项测试、两套真实编码器各一图加载和启动器检查。科研结果使用 P3 记录的原运行环境。
