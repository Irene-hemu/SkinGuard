# MONET 本地工程验收

官方 Hugging Face 权重固定在 suinleelab/monet 的 1d1efd0b8d61bde82cde22d2e93c28d73441f29e。实际下载的 safetensors 为 1,710,537,716 字节，按上游 LFS 发布的 SHA-256 校验。各官方处理器和分词文件也逐一固定哈希。只做本地非商业研究，模型权重和 PAD 病例级结果留在忽略目录。[官方模型卡](https://huggingface.co/suinleelab/monet/tree/1d1efd0b8d61bde82cde22d2e93c28d73441f29e) · [官方示例](https://github.com/suinleelab/MONET#using-huggingface-clip-implementation) · [上游许可](https://github.com/suinleelab/MONET/blob/main/LICENSE)

## 实测

使用官方 Transformers CLIP 接口和冻结处理器，在一张 PAD 开发图像上得到 768 维图像与文本 embedding，归一化 L2 误差不超过 1.2e-7。独立余弦结果与官方图文 forward 的温度还原结果最大差 5.96e-8，同图再编码最大差为 0。原始实测在分层抽取的 48 张 PAD policy_validation 临床照片上成功获取 48×12 个相似度，单次请求中位数约 0.407 秒。文本模板在模型加载时批量编码并缓存。对同一观察缓存重放 48 次，聚合表逐字节相同，实际图像前向为 0。若在受预算运行中调用工具，缓存命中仍按观察工具计 1 次逻辑前向。[官方接口复算](official_api_parity.json) · [开发记录](development_inference.json) · [概念分布](development_concept_diagnostics.csv)

## 概念审核状态

概念词表包括 9 个沿用 SkinCon 术语的候选及 3 个明确自定义的临床照片 prompt。词表提供可观察定义和不可判读条件。12 个候选目前只显示原始 embedding cosine，等级为 unknown。没有经过两位成员的独立审核，概念正负例计数均为 0，AUROC/AP 不可估计，自动医学触发及风险头禁用。图像输入范围限 PAD 的风险拟合和开发验证分区。皮肤镜、DDI、正式测试和 ROI 概念运行均未开放。[词表](concept_registry.json) · [SkinCon 定义背景](https://skincon-dataset.github.io/) · [观察 schema](observation_schema.json)

两份本机空标注表在忽略目录 .runtime/phase3/monet/annotation/ 的固定样本子目录。标注者使用本机映射定位图像，互相独立填写 present、absent、uncertain 或 not_applicable。同一概念需至少 5 个一致可见和 5 个一致不可见样本后才计算方向、AUROC/AP，并记录分歧。后续工程启用需按原任务书门槛决策及另行锁定。没有实际录入的表只能作为待审查模板。

## 复算

依赖安装至 .runtime/phase3/monet/deps 的专用目录，现有主 Python 环境未被修改。使用 Phase 1 已验证的 Linux Python 3.11 CPU 运行时。

    .runtime/clean-cpu-venv/bin/python -m pip install --no-deps --target .runtime/phase3/monet/deps -r phase3/monet/requirements-monet.txt
    PYTHONPATH=src .runtime/clean-cpu-venv/bin/python -m pytest -q tests/test_phase3_monet.py
    PYTHONPATH=src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 .runtime/clean-cpu-venv/bin/python scripts/phase3_monet_audit.py --out .runtime/phase3/monet/local_recheck

如需首次重下载，在上游固定 revision 的文件解析 URL 获取 source_integrity.json 中列出的文件，保存到 .runtime/phase3/monet/model。所有文件经哈希验证后才装载，运行时使用 local_files_only 和 safetensors。下载前可复用已配置的公开资源代理，病例推理无需联网。
