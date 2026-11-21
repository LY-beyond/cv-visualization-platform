"""CLIP 双塔图文对齐：轻量图像塔 + 文本塔 + 对称 InfoNCE，可现场训练。

设计取舍：
- 官方 CLIP 的图像塔是 ViT、文本塔是 Transformer，参数量与权重都不适合课堂 CPU；
- 本模块保留 CLIP 的核心机制：两个独立编码器、L2 归一化嵌入、可学习温度、
  对称 InfoNCE（图像→文本与文本→图像两个方向的交叉熵取平均）；
- 图像塔用 4 层卷积把 64×64 图像压到 128 维；文本塔用 hashing 词桶
  EmbeddingBag（无需词表文件）+ MLP，把 prompt 编码到同一 128 维空间；
- 数据集 cifar10_text_pairs 为每条样本附带 text prompt，评估时用 10 条类别
  prompt 做 zero-shot 分类，并把嵌入导出到 storage/exports/clip_embeddings.json，
  供前端 CLIP 实验室加载展示。
"""

import json
import math
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import STORAGE_DIR, TRAIN_MAX_EPOCHS, TRAIN_TIMEOUT_SECONDS
from app.core.paths import dataset_dir
from app.datasets.base import BaseDataset
from app.models.base import BaseModelHandler
from app.schemas.common import ParamSpec
from app.schemas.model import MetricEntry, ModelMeta, PreprocessSpec
from app.schemas.training import ErrorSample, EvaluationResult, MetricPoint
from app.trainer.metrics import accuracy as compute_accuracy
from app.trainer.metrics import confusion_matrix

try:
    import torch
    import torch.nn.functional as F
    from torch import nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

INPUT_SIZE = 64
EMBED_DIM = 128
TEXT_BUCKETS = 1024
TEXT_EMBED = 64
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASS_PROMPT = "a photo of a {label}"
DEFAULT_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
ERROR_SAMPLE_LIMIT = 8
EXPORT_LIMIT = 500
EMBEDDING_LIMIT = 300

_PREPROCESS = PreprocessSpec(
    input_size=[INPUT_SIZE, INPUT_SIZE],
    channel_order="RGB",
    mean=list(CIFAR_MEAN),
    std=list(CIFAR_STD),
    resize="stretch",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise NotImplementedError("未安装 PyTorch，无法训练 CLIP 双塔模型。")


def _hyperparams() -> List[ParamSpec]:
    return [
        ParamSpec(name="epochs", label="训练轮数", type="slider", default=12, minimum=3, maximum=20, step=1,
                  description="CIFAR-10 图文对，CPU 单轮约 3 秒；12 轮后 zero-shot Top-1 实测约 0.41。"),
        ParamSpec(name="lr", label="学习率", type="slider", default=0.002, minimum=0.0005, maximum=0.01, step=0.0005),
        ParamSpec(name="batch_size", label="批大小", type="slider", default=32, minimum=8, maximum=64, step=8),
    ]


def _norm(channels: int) -> Any:
    return nn.GroupNorm(4, channels)


def _bucket(token: str, buckets: int = TEXT_BUCKETS) -> int:
    """FNV-1a hashing：把 token 映射到固定词桶，避免维护词表。"""
    value = 2166136261
    for char in token:
        value ^= ord(char)
        value = (value * 16777619) & 0xFFFFFFFF
    return value % buckets


def _encode_texts(texts: List[str]) -> Tuple[Any, Any]:
    ids: List[int] = []
    offsets: List[int] = []
    for text in texts:
        offsets.append(len(ids))
        tokens = _TOKEN_RE.findall(str(text).lower()) or ["empty"]
        ids.extend(_bucket(token) for token in tokens)
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


class TextTower(nn.Module):
    """文本塔：hashing 词桶 EmbeddingBag + MLP → 归一化 128 维向量。"""

    def __init__(self, buckets: int = TEXT_BUCKETS, embed_dim: int = TEXT_EMBED, out_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(buckets, embed_dim, mode="mean")
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, ids: Any, offsets: Any) -> Any:
        pooled = self.embedding(ids, offsets)
        return F.normalize(self.mlp(pooled), dim=-1)


class ClipDualEncoder(nn.Module):
    """双塔 + 可学习温度：logits = exp(logit_scale) · I · Tᵀ。"""

    def __init__(self, out_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.image_tower = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), _norm(32), nn.ReLU(),      # 64→32
            nn.Conv2d(32, 64, 3, 2, 1), _norm(64), nn.ReLU(),     # 32→16
            nn.Conv2d(64, 128, 3, 2, 1), _norm(128), nn.ReLU(),   # 16→8
            nn.Conv2d(128, 128, 3, 2, 1), _norm(128), nn.ReLU(),  # 8→4
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(128, out_dim),
        )
        self.text_tower = TextTower(out_dim=out_dim)
        # CLIP 的初始温度约 0.07，logit_scale = log(1 / 0.07) ≈ 2.659
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def forward(self, images: Any, text_ids: Any, text_offsets: Any) -> Tuple[Any, Any, Any]:
        image_embed = F.normalize(self.image_tower(images), dim=-1)
        text_embed = self.text_tower(text_ids, text_offsets)
        logits = self.logit_scale.exp() * image_embed @ text_embed.t()
        return logits, image_embed, text_embed


def _load_split(
    dataset: BaseDataset, split: str, class_names: List[str]
) -> Tuple[Any, Any, List[str]]:
    """读取图像张量、标签与每条样本的 text prompt。"""
    root = dataset_dir(dataset.meta.id)
    records = dataset.samples(split)
    images: List[np.ndarray] = []
    labels: List[int] = []
    texts: List[str] = []
    mean = np.asarray(CIFAR_MEAN, dtype=np.float32)
    std = np.asarray(CIFAR_STD, dtype=np.float32)

    for raw in records:
        relative = raw.get("path")
        label = raw.get("label")
        if not relative or not isinstance(label, int) or not (0 <= label < len(class_names)):
            continue
        path = root / relative
        if not path.exists():
            continue
        try:
            with Image.open(path) as image:
                array = np.asarray(
                    image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR),
                    dtype=np.float32,
                )
        except (UnidentifiedImageError, OSError):
            continue
        normalized = (array / 255.0 - mean) / std
        images.append(normalized.transpose(2, 0, 1))
        labels.append(label)
        texts.append(str(raw.get("text") or CLASS_PROMPT.format(label=class_names[label])))

    if not images:
        return (
            torch.zeros((0, 3, INPUT_SIZE, INPUT_SIZE), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.long),
            [],
        )
    return (
        torch.from_numpy(np.stack(images).astype(np.float32)),
        torch.tensor(labels, dtype=torch.long),
        texts,
    )


def _symmetric_loss(logits: Any) -> Any:
    targets = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


class ClipDualEncoderHandler(BaseModelHandler):
    def __init__(self, meta: ModelMeta) -> None:
        super().__init__(meta)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def build(self, **kwargs: Any) -> Any:
        _require_torch()
        return ClipDualEncoder(out_dim=int(kwargs.get("out_dim", EMBED_DIM)))

    def epochs_for(self, hyperparams: Dict[str, Any]) -> int:
        try:
            return max(1, min(int(hyperparams.get("epochs", 12)), TRAIN_MAX_EPOCHS))
        except (TypeError, ValueError):
            return 12

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------
    def train(self, dataset: BaseDataset, hyperparams: Dict[str, Any], emit: Callable[[MetricPoint], None]) -> None:
        _require_torch()
        class_names = list(dataset.meta.class_names) or DEFAULT_CLASSES
        train_x, train_y, train_texts = _load_split(dataset, "train", class_names)
        if train_x.shape[0] == 0:
            raise ValueError("cifar10_text_pairs 缺少训练样本，请先运行 scripts/prepare_cifar10_text_pairs.py")
        test_x, test_y, _ = _load_split(dataset, "test", class_names)

        model = ClipDualEncoder()
        seed = int(hyperparams.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(hyperparams.get("lr", 0.002)), weight_decay=1e-4)
        epochs = self.epochs_for(hyperparams)
        batch_size = max(8, min(int(hyperparams.get("batch_size", 32)), 64))
        sample_count = int(train_x.shape[0])

        class_prompts = [CLASS_PROMPT.format(label=name) for name in class_names]
        class_ids, class_offsets = _encode_texts(class_prompts)

        start = time.time()
        for epoch in range(1, epochs + 1):
            if time.time() - start > TRAIN_TIMEOUT_SECONDS:
                break

            model.train()
            permutation = torch.randperm(sample_count)
            total_loss = 0.0
            correct = 0
            total = 0

            for offset in range(0, sample_count, batch_size):
                if time.time() - start > TRAIN_TIMEOUT_SECONDS:
                    break
                indices = permutation[offset: offset + batch_size].tolist()
                if len(indices) < 2:  # 单样本无法构造负样本
                    continue
                images = train_x[indices]
                labels = train_y[indices]
                text_ids, text_offsets = _encode_texts([train_texts[index] for index in indices])

                logits, _image_embed, _text_embed = model(images, text_ids, text_offsets)
                loss = _symmetric_loss(logits)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                correct += int((logits.argmax(dim=1) == torch.arange(len(indices))).sum().item())
                total += len(indices)

            val_loss: Optional[float] = None
            val_accuracy: Optional[float] = None
            if test_x.shape[0] > 0:
                model.eval()
                with torch.no_grad():
                    class_embed = model.text_tower(class_ids, class_offsets)
                    embeddings = []
                    for offset in range(0, test_x.shape[0], 128):
                        chunk = test_x[offset: offset + 128]
                        embeddings.append(F.normalize(model.image_tower(chunk), dim=-1))
                    image_embed = torch.cat(embeddings, dim=0)
                    val_logits = image_embed @ class_embed.t()
                    val_loss = float(F.cross_entropy(val_logits, test_y).item())
                    val_accuracy = float((val_logits.argmax(dim=1) == test_y).float().mean().item())

            steps = max(1, total // batch_size) if total else 1
            emit(MetricPoint(
                epoch=epoch,
                loss=round(total_loss / steps, 4),
                accuracy=round(correct / max(total, 1), 4),
                val_loss=round(val_loss, 4) if val_loss is not None else None,
                val_accuracy=round(val_accuracy, 4) if val_accuracy is not None else None,
            ))

        self._cache[dataset.meta.id] = {
            "model": model,
            "class_names": class_names,
            "class_prompts": class_prompts,
            "test_x": test_x,
            "test_y": test_y,
            "epochs": epochs,
        }

    # ------------------------------------------------------------------
    # 评估 + 导出
    # ------------------------------------------------------------------
    def evaluate(self, dataset: BaseDataset, **kwargs: Any) -> EvaluationResult:
        _require_torch()
        cache = self._cache.get(dataset.meta.id)
        if cache is None:
            raise NotImplementedError("CLIP 双塔尚未在该数据集上训练，请先创建训练任务")

        model: ClipDualEncoder = cache["model"]
        class_names: List[str] = cache["class_names"]
        class_prompts: List[str] = cache["class_prompts"]
        test_x = cache["test_x"]
        test_y = cache["test_y"]
        if test_x.shape[0] == 0:
            raise ValueError("数据集缺少测试样本，无法评估")

        model.eval()
        class_ids, class_offsets = _encode_texts(class_prompts)
        with torch.no_grad():
            class_embed = model.text_tower(class_ids, class_offsets)
            chunks = []
            for offset in range(0, test_x.shape[0], 128):
                chunks.append(F.normalize(model.image_tower(test_x[offset: offset + 128]), dim=-1))
            image_embed = torch.cat(chunks, dim=0)
            logits = image_embed @ class_embed.t()

        probabilities = torch.softmax(logits, dim=1).numpy()
        predictions = logits.argmax(dim=1).numpy()
        targets = test_y.numpy()
        num_classes = len(class_names)

        top5_accuracy = None
        if num_classes >= 5:
            top5 = np.argsort(-probabilities, axis=1)[:, :5]
            hits = sum(1 for row, target in zip(top5, targets) if target in row)
            top5_accuracy = round(hits / len(targets), 4)

        result_accuracy = round(compute_accuracy(predictions.tolist(), targets.tolist()), 4)
        error_samples = [
            ErrorSample(
                dataset_id=dataset.meta.id,
                index=int(index),
                true_label=class_names[int(targets[index])],
                predicted_label=class_names[int(predictions[index])],
                url=f"/api/datasets/{dataset.meta.id}/samples/test/{int(index)}/image",
            )
            for index in np.where(predictions != targets)[0][:ERROR_SAMPLE_LIMIT]
        ]

        embedding_points: List[Dict[str, Any]] = []
        if image_embed.shape[0] > 0:
            try:
                from sklearn.decomposition import PCA

                sample = image_embed[:EMBEDDING_LIMIT].numpy()
                coords = PCA(n_components=2, random_state=0).fit_transform(sample) if sample.shape[0] >= 2 else np.zeros((sample.shape[0], 2))
                for index in range(sample.shape[0]):
                    label = int(targets[index])
                    embedding_points.append({
                        "x": round(float(coords[index, 0]), 4),
                        "y": round(float(coords[index, 1]), 4),
                        "label": class_names[label] if 0 <= label < num_classes else str(label),
                    })
            except Exception:  # noqa: BLE001 投影失败不影响评估
                embedding_points = []

        # 导出真实图文向量，供前端 CLIP 实验室加载
        try:
            limit = min(EXPORT_LIMIT, int(image_embed.shape[0]))
            images_payload = [
                {
                    "label": class_names[int(targets[index])],
                    "name": f"{class_names[int(targets[index])]}#{index}",
                    "vector": [round(float(value), 5) for value in image_embed[index].tolist()],
                }
                for index in range(limit)
            ]
            texts_payload = [
                {
                    "label": class_names[index],
                    "prompt": class_prompts[index],
                    "vector": [round(float(value), 5) for value in class_embed[index].tolist()],
                }
                for index in range(num_classes)
            ]
            payload = {
                "meta": {
                    "dataset": dataset.meta.id,
                    "model": self.meta.id,
                    "dim": int(image_embed.shape[1]),
                    "epochs": int(cache.get("epochs", 0)),
                    "accuracy": result_accuracy,
                    "note": "对称 InfoNCE + 可学习温度；文本塔使用 hashing 词桶 EmbeddingBag。",
                },
                "images": images_payload,
                "texts": texts_payload,
            }
            export_dir = STORAGE_DIR / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            (export_dir / "clip_embeddings.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:  # noqa: BLE001 导出失败不推翻评估
            pass

        return EvaluationResult(
            task_id="",
            accuracy=result_accuracy,
            top5_accuracy=top5_accuracy,
            confusion_matrix=confusion_matrix(predictions.tolist(), targets.tolist(), num_classes),
            class_names=class_names,
            error_samples=error_samples,
            embedding=embedding_points,
        )


CLIP_TRAINABLE: List[ModelMeta] = [
    ModelMeta(
        id="clip_dual_encoder",
        name="CLIP 双塔图文对齐（可训练）",
        alias="对称 InfoNCE",
        chapter="ch9",
        task="图文对齐",
        level="trainable",
        year=2021,
        venue="ICML 2021",
        paper_url="https://arxiv.org/abs/2103.00020",
        code_url="https://github.com/openai/CLIP",
        innovation="用两个独立编码器把图像与文本映射到同一向量空间，通过对称 InfoNCE 拉近正样本、推远负样本，从而无需分类头即可完成 zero-shot 分类。",
        params="约 35 万（教学简化版）",
        structure_note="图像塔：4 层卷积 + 全局池化 + Linear(128)；文本塔：1024 桶 EmbeddingBag + 两层 MLP；双塔输出 L2 归一化，logits = exp(logit_scale)·I·Tᵀ，损失为双向交叉熵平均。",
        pros=["结构保留 CLIP 的核心机制，CPU 可现场训练", "训练后导出图文向量，前端实验室可直接加载"],
        cons=["图像塔不是 ViT，语义能力弱于官方权重", "文本塔基于 hash 词桶，不具备真实语言理解"],
        datasets=["cifar10_text_pairs"],
        hyperparams=_hyperparams(),
        preprocess=_PREPROCESS,
        labels=DEFAULT_CLASSES,
        metrics=[
            MetricEntry(name="Zero-shot Top-1", value=0.414, note="CIFAR-10 测试集 500 张，12 轮实测"),
            MetricEntry(name="Zero-shot Top-5", value=0.894, note="同上，候选为 10 条类别 prompt"),
            MetricEntry(name="12 轮训练耗时", value=37.3, note="CPU 实测（秒）"),
        ],
        implemented=True,
    ),
]
