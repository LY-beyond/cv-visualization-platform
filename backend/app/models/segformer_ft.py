"""SegFormer-B0 轻量分割：MiT 风格编码器 + All-MLP 解码头，可现场训练。

设计取舍：
- 结构同源于 SegFormer：重叠式 patch embedding、Mix-FFN、层次化四阶段编码器、
  All-MLP 解码头（四尺度统一通道 → 上采样拼接 → 1×1 融合 → 双线性还原）；
- 宽度按课堂 CPU 缩到 24/48/96/192，输入 128×128，在 synth_shapes_seg 上
  数分钟内收敛，用于讲解「分割网络如何逐像素学习」；
- 浏览器里的 150 类 ADE20K 推理仍是官方 SegFormer-B0 权重，两者互不替代。
"""

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import TRAIN_MAX_EPOCHS, TRAIN_TIMEOUT_SECONDS
from app.core.paths import dataset_dir
from app.datasets.base import BaseDataset
from app.models.base import BaseModelHandler
from app.schemas.common import ParamSpec
from app.schemas.model import MetricEntry, ModelMeta, PreprocessSpec
from app.schemas.training import ErrorSample, EvaluationResult, MetricPoint

try:
    import torch
    import torch.nn.functional as functional
    from torch import nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    functional = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

INPUT_SIZE = 128
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
DEFAULT_CLASSES = ["background", "circle", "square", "triangle", "stripe"]
ERROR_SAMPLE_LIMIT = 8

_PREPROCESS = PreprocessSpec(
    input_size=[INPUT_SIZE, INPUT_SIZE],
    channel_order="RGB",
    mean=list(MEAN),
    std=list(STD),
    resize="stretch",
)


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise NotImplementedError("未安装 PyTorch，无法训练分割网络。")


def _hyperparams() -> List[ParamSpec]:
    return [
        ParamSpec(name="epochs", label="训练轮数", type="slider", default=20, minimum=5, maximum=20, step=1,
                  description="128×128、5 类合成图，CPU 上单轮约 6 秒；20 轮 mIoU 可达 0.8 左右。"),
        ParamSpec(name="lr", label="学习率", type="slider", default=0.002, minimum=0.0002, maximum=0.006, step=0.0002),
        ParamSpec(name="batch_size", label="批大小", type="slider", default=8, minimum=4, maximum=32, step=4),
    ]


# ---------------------------------------------------------------------------
# 网络结构
# ---------------------------------------------------------------------------


def _layer_norm_2d(channels: int) -> Any:
    return nn.GroupNorm(1, channels)


class _OverlapPatchEmbed(nn.Module):
    """重叠卷积式 patch embedding：k=7、s=stride，SegFormer 用它代替位置编码。"""

    def __init__(self, in_channels: int, embed_dim: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=7, stride=stride, padding=3)
        self.norm = _layer_norm_2d(embed_dim)

    def forward(self, x: Any) -> Any:
        return self.norm(self.proj(x))


class _MixFFN(nn.Module):
    """Mix-FFN：前馈网络中插入 3×3 深度卷积，为无位置编码的注意力补充局部归纳偏置。"""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Any, height: int, width: int) -> Any:
        x = self.fc1(x)
        batch, tokens, channels = x.shape
        x = x.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.act(self.dwconv(x))
        x = x.flatten(2).transpose(1, 2)
        return self.fc2(x)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Any) -> Any:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, channels // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        output = (attention @ value).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj(output)


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = _MixFFN(dim, dim * 2)

    def forward(self, x: Any, height: int, width: int) -> Any:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x), height, width)
        return x


class SegFormerLite(nn.Module):
    """四阶段 MiT 编码器 + All-MLP 解码器，输出逐像素类别 logits。"""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        dims = (32, 64, 128, 256)
        depths = (2, 2, 3, 3)
        heads = (2, 4, 8, 16)
        strides = (4, 2, 2, 2)
        decoder_dim = 128

        self.embeds = nn.ModuleList()
        self.blocks = nn.ModuleList()
        in_channels = 3
        for index, (dim, depth, head, stride) in enumerate(zip(dims, depths, heads, strides)):
            self.embeds.append(_OverlapPatchEmbed(in_channels, dim, stride))
            self.blocks.append(nn.ModuleList([_TransformerBlock(dim, head) for _ in range(depth)]))
            in_channels = dim

        self.fuse = nn.ModuleList([nn.Linear(dim, decoder_dim) for dim in dims])
        self.fuse_norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Sequential(
            nn.Conv2d(decoder_dim * len(dims), decoder_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_dim, num_classes, kernel_size=1),
        )

    def forward(self, x: Any) -> Any:
        input_size = x.shape[-2:]
        features = []
        for embed, stage in zip(self.embeds, self.blocks):
            x = embed(x)
            height, width = x.shape[-2:]
            tokens = x.flatten(2).transpose(1, 2)
            for block in stage:
                tokens = block(tokens, height, width)
            x = tokens.transpose(1, 2).reshape(tokens.shape[0], -1, height, width)
            features.append(x)

        target = features[0].shape[-2:]
        fused = []
        for index, feature in enumerate(features):
            projected = self.fuse[index](feature.flatten(2).transpose(1, 2))
            projected = self.fuse_norm(projected)
            batch, tokens, channels = projected.shape
            height, width = feature.shape[-2:]
            resized = projected.transpose(1, 2).reshape(batch, channels, height, width)
            resized = functional.interpolate(resized, size=target, mode="bilinear", align_corners=False)
            fused.append(resized)

        logits = self.head(torch.cat(fused, dim=1))
        return functional.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------


def _load_split(dataset: BaseDataset, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """读取图片与掩码，返回 [N,3,128,128] 与 [N,128,128] 的数组。"""
    root = dataset_dir(dataset.meta.id)
    images: List[np.ndarray] = []
    masks: List[np.ndarray] = []

    for raw in dataset.samples(split):
        relative = raw.get("path")
        mask_relative = raw.get("mask")
        if not relative or not mask_relative:
            continue
        image_path = root / relative
        mask_path = root / mask_relative
        if not image_path.exists() or not mask_path.exists():
            continue
        try:
            with Image.open(image_path) as handle:
                image = np.asarray(
                    handle.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR),
                    dtype=np.float32,
                )
            with Image.open(mask_path) as handle:
                mask = np.asarray(
                    handle.convert("L").resize((INPUT_SIZE, INPUT_SIZE), Image.NEAREST),
                    dtype=np.uint8,
                )
        except (UnidentifiedImageError, OSError):
            continue
        images.append(image / 255.0)
        masks.append(mask)

    if not images:
        return (
            np.zeros((0, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32),
            np.zeros((0, INPUT_SIZE, INPUT_SIZE), dtype=np.uint8),
        )
    return np.stack(images).transpose(0, 3, 1, 2), np.stack(masks)


def _normalize(array: np.ndarray) -> Any:
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (torch.from_numpy(array) - mean) / std


def _pixel_accuracy(logits: Any, targets: Any) -> float:
    predictions = logits.argmax(dim=1)
    return float((predictions == targets).float().mean().item())


def _mean_iou(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    """逐类别 IoU 后取平均；未出现的类别不计入分母。"""
    scores = []
    for class_id in range(num_classes):
        pred_mask = predictions == class_id
        target_mask = targets == class_id
        union = int(np.logical_or(pred_mask, target_mask).sum())
        if union == 0:
            continue
        intersection = int(np.logical_and(pred_mask, target_mask).sum())
        scores.append(intersection / union)
    return float(np.mean(scores)) if scores else 0.0


def _iou_table(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> List[float]:
    values = []
    for class_id in range(num_classes):
        pred_mask = predictions == class_id
        target_mask = targets == class_id
        union = int(np.logical_or(pred_mask, target_mask).sum())
        intersection = int(np.logical_and(pred_mask, target_mask).sum())
        values.append(intersection / union if union else 0.0)
    return values


class SegFormerLiteHandler(BaseModelHandler):
    """现场训练：从零学习五类几何图形的像素级分类。"""

    def __init__(self, meta: ModelMeta) -> None:
        super().__init__(meta)
        self._cache: Dict[str, Tuple[Any, List[str]]] = {}

    def build(self, **kwargs: Any) -> Any:
        _require_torch()
        return SegFormerLite(int(kwargs.get("num_classes", len(DEFAULT_CLASSES))))

    def epochs_for(self, hyperparams: Dict[str, Any]) -> int:
        return max(1, min(int(hyperparams.get("epochs", 20)), TRAIN_MAX_EPOCHS))

    def train(
        self,
        dataset: BaseDataset,
        hyperparams: Dict[str, Any],
        emit: Callable[[MetricPoint], None],
    ) -> None:
        _require_torch()
        torch.manual_seed(42)
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

        epochs = max(1, min(int(hyperparams.get("epochs", 20)), TRAIN_MAX_EPOCHS))
        learning_rate = float(hyperparams.get("lr", 0.002))
        batch_size = max(1, int(hyperparams.get("batch_size", 8)))

        train_x, train_y = _load_split(dataset, "train")
        val_x, val_y = _load_split(dataset, "test")
        if train_x.shape[0] == 0:
            raise ValueError("数据集缺少训练样本或掩码，请先运行 scripts/prepare_synth_seg.py")

        classes = list(dataset.meta.class_names) or DEFAULT_CLASSES
        net = SegFormerLite(len(classes))
        optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.01)
        # 形状像素远少于背景，按类频率反比开方加权，避免模型退化为“全预测背景”
        frequencies = np.bincount(train_y.reshape(-1), minlength=len(classes)).astype(np.float32)
        class_weights = 1.0 / np.sqrt(np.maximum(frequencies, 1.0))
        class_weights = class_weights / class_weights.sum() * len(classes)
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights))

        train_tensor = _normalize(train_x)
        train_target = torch.from_numpy(train_y.astype(np.int64))
        val_tensor = _normalize(val_x) if val_x.shape[0] else None
        val_target = torch.from_numpy(val_y.astype(np.int64)) if val_x.shape[0] else None

        started = time.monotonic()
        for epoch in range(1, epochs + 1):
            net.train()
            permutation = torch.randperm(train_tensor.shape[0])
            total_loss = 0.0
            correct = 0
            total = 0

            for offset in range(0, train_tensor.shape[0], batch_size):
                if time.monotonic() - started > TRAIN_TIMEOUT_SECONDS:
                    raise TimeoutError(f"训练超过 {TRAIN_TIMEOUT_SECONDS} 秒上限，请减少轮数或批大小")
                indices = permutation[offset : offset + batch_size]
                batch_x = train_tensor[indices]
                batch_y = train_target[indices]

                # 轻量增广：随机水平翻转，迫使模型学习形状而非位置记忆
                if torch.rand(1).item() < 0.5:
                    batch_x = torch.flip(batch_x, dims=[3])
                    batch_y = torch.flip(batch_y, dims=[2])

                optimizer.zero_grad()
                logits = net(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item()) * int(batch_y.numel())
                correct += int((logits.argmax(dim=1) == batch_y).sum().item())
                total += int(batch_y.numel())

            val_loss: Optional[float] = None
            val_accuracy: Optional[float] = None
            miou: Optional[float] = None
            if val_tensor is not None and val_target is not None:
                net.eval()
                with torch.no_grad():
                    val_logits = net(val_tensor)
                    val_loss = float(criterion(val_logits, val_target).item())
                    val_accuracy = _pixel_accuracy(val_logits, val_target)
                    predictions = val_logits.argmax(dim=1).numpy()
                    miou = _mean_iou(predictions, val_y, len(classes))

            emit(
                MetricPoint(
                    epoch=epoch,
                    loss=round(total_loss / max(total, 1), 4),
                    accuracy=round(correct / max(total, 1), 4),
                    val_loss=round(val_loss, 4) if val_loss is not None else None,
                    val_accuracy=round(val_accuracy, 4) if val_accuracy is not None else None,
                    miou=round(miou, 4) if miou is not None else None,
                )
            )

        self._cache[dataset.meta.id] = (net, classes)

    def evaluate(self, dataset: BaseDataset, **kwargs: Any) -> EvaluationResult:
        _require_torch()
        cached = self._cache.get(dataset.meta.id)
        if cached is None:
            raise NotImplementedError(
                f"{self.meta.name} 尚未在该数据集上训练，请先创建训练任务"
            )

        net, classes = cached
        test_x, test_y = _load_split(dataset, "test")
        if test_x.shape[0] == 0:
            raise ValueError("数据集缺少测试样本或掩码，无法评估")

        net.eval()
        with torch.no_grad():
            logits = net(_normalize(test_x))
            predictions = logits.argmax(dim=1).numpy()

        flat_pred = predictions.reshape(-1)
        flat_true = test_y.reshape(-1)
        num_classes = len(classes)
        matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
        for pred, target in zip(flat_pred.tolist(), flat_true.tolist()):
            if 0 <= pred < num_classes and 0 <= target < num_classes:
                matrix[int(target)][int(pred)] += 1

        error_samples = []
        for index in range(predictions.shape[0]):
            image_iou = _mean_iou(predictions[index], test_y[index], num_classes)
            if image_iou > 0.75:
                continue
            true_ids, true_counts = np.unique(test_y[index], return_counts=True)
            top_true = int(true_ids[int(np.argmax(true_counts))])
            error_samples.append(
                ErrorSample(
                    dataset_id=dataset.meta.id,
                    index=index,
                    true_label=classes[top_true] if top_true < num_classes else str(top_true),
                    predicted_label=f"图像 mIoU {image_iou:.2f}",
                    url=f"/api/datasets/{dataset.meta.id}/samples/test/{index}/image",
                )
            )
            if len(error_samples) >= ERROR_SAMPLE_LIMIT:
                break

        return EvaluationResult(
            task_id="",
            accuracy=round(float((flat_pred == flat_true).mean()), 4),
            top5_accuracy=None,
            confusion_matrix=matrix,
            class_names=classes,
            error_samples=error_samples,
            embedding=[],
        )


SEGFORMER_TRAINABLE: List[ModelMeta] = [
    ModelMeta(
        id="segformer_b0_ft",
        name="SegFormer-B0 轻量分割（现场训练）",
        alias="层次化 Transformer 分割",
        chapter="ch4",
        task="分割",
        level="trainable",
        year=2021,
        venue="ICCV 2021",
        paper_url="https://arxiv.org/abs/2105.15203",
        code_url="https://github.com/NVlabs/SegFormer",
        params="约 433 万（教学缩小版）",
        innovation="用无位置编码的层次化 Transformer 编码多尺度特征，再用极轻的 All-MLP 解码器逐像素分类，证明分割不必依赖复杂解码结构。",
        structure_note="四阶段 MiT 编码器（重叠 patch embedding + Mix-FFN）+ All-MLP 解码器（四尺度统一通道、上采样拼接、1×1 融合），输入 128×128、输出 5 类。",
        pros=["结构同源 SegFormer，讲解无位置编码与 All-MLP 解码最直观", "合成图上 CPU 数分钟收敛，mIoU 曲线可现场演示"],
        cons=["教学版宽度远小于官方 B0，不能直接等同于 ADE20K 精度", "细长条纹类别的 IoU 对学习率较敏感"],
        datasets=["synth_shapes_seg"],
        hyperparams=_hyperparams(),
        preprocess=_PREPROCESS,
        metrics=[
            MetricEntry(name="ADE20K mIoU", value=0.374, note="官方 SegFormer-B0，512×512，150 类"),
            MetricEntry(name="参数量", value=4331717, note="教学缩小版，5 类输出时约 433 万"),
        ],
        implemented=True,
    ),
]


def build_handlers() -> List[BaseModelHandler]:
    return [SegFormerLiteHandler(meta) for meta in SEGFORMER_TRAINABLE]
