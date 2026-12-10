# 来源与第三方组件

- PAD-UFES-20 v1 由 Pacheco 等发布，CC BY 4.0。仓库记录分组计数和方法，不分发图像。 [Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1)
- EfficientNet-B0 使用 TorchVision 官方 ImageNet 权重，DINOv2 按 Meta 官方固定版本和权重本地加载，模型文件独立获取。 [TorchVision](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html) [DINOv2](https://github.com/facebookresearch/dinov2)
- Python 服务依赖 FastAPI、Uvicorn、PyTorch、scikit-learn、Pillow 与 JSON Schema 等包，运行版本见依赖文件。
- 本地知识卡是对七个公开来源的项目摘要，来源与使用边界见 corpus/cards.json。
- 数学契约和若干回归测试来自用户提供的 SkinGuard 实施包。
