"""YOLO 风格检测头轻量复刻：多尺度 backbone + 单锚点解码头，可现场训练。

设计取舍：
- 与 YOLO 一致采用 stride 8/16/32 的三尺度特征图，每个格子预测
  1 个 objectness、4 个归一化框坐标与 3 类得分；
- 宽度缩到 16/32/64/128、输入 192×192，在 synth_detect 上 CPU 十余秒即可收敛；
- 训练指标包含 loss_box / loss_cls / precision / recall / mAP@0.5，
  用于讲解检测任务与分类任务在评估上的差异。
"""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

INPUT_SIZE = 192
STRIDES = (8, 16, 32)
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
DEFAULT_CLASSES = ["circle", "square", "triangle"]
CONF_THRESHOLD = 0.5
MAP_CONF_FLOOR = 0.05
IOU_THRESHOLD = 0.5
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
        raise NotImplementedError("未安装 PyTorch，无法训练检测网络。")


def _hyperparams() -> List[ParamSpec]:
    return [
        ParamSpec(name="epochs", label="训练轮数", type="slider", default=12, minimum=6, maximum=20, step=1,
                  description="640 张 320×320 合成图、192×192 输入，CPU 单轮约 7 秒；12 轮 mAP@0.5 约 0.9。"),
        ParamSpec(name="lr", label="学习率", type="slider", default=0.006, minimum=0.002, maximum=0.01, step=0.0005,
                  description="配合余弦退火，前段大步长快速学出形状与位置。"),
        ParamSpec(name="batch_size", label="批大小", type="slider", default=16, minimum=8, maximum=32, step=8),
    ]


# ---------------------------------------------------------------------------
# 网络结构
# ---------------------------------------------------------------------------


def _conv_block(in_channels: int, out_channels: int, stride: int = 1) -> Any:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class YoloLite(nn.Module):
    """三尺度单锚点检测器：P3/P4/P5 分别负责小 / 中 / 大目标。"""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stem = _conv_block(3, 16, 2)          # 96
        self.stage2 = nn.Sequential(_conv_block(16, 32, 2), _conv_block(32, 32))   # 48
        self.stage3 = nn.Sequential(_conv_block(32, 32, 2), _conv_block(32, 32))   # 24
        self.stage4 = nn.Sequential(_conv_block(32, 64, 2), _conv_block(64, 64))   # 12
        self.stage5 = nn.Sequential(_conv_block(64, 128, 2), _conv_block(128, 128))  # 6
        out_channels = 5 + num_classes
        self.heads = nn.ModuleList(
            [
                nn.Sequential(_conv_block(32, 32), nn.Conv2d(32, out_channels, 1)),
                nn.Sequential(_conv_block(64, 64), nn.Conv2d(64, out_channels, 1)),
                nn.Sequential(_conv_block(128, 128), nn.Conv2d(128, out_channels, 1)),
            ]
        )

    def forward(self, batch: Any) -> List[Any]:
        features = self.stem(batch)
        stage2 = self.stage2(features)
        p3 = self.stage3(stage2)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return [head(feature) for head, feature in zip(self.heads, (p3, p4, p5))]


# ---------------------------------------------------------------------------
# 标签编码与损失
# ---------------------------------------------------------------------------


def _scale_for_box(width: float, height: float) -> int:
    size = math.sqrt(max(width * height, 1e-6))
    if size < 0.17:
        return 0
    if size < 0.23:
        return 1
    return 2


def _encode_targets(
    boxes: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> List[Any]:
    """把归一化 xyxy 框写入三个尺度的网格目标张量。

    每个目标只在按尺寸选中的尺度上标注，并把中心格及其 3×3 邻域都设为正样本：
    单个中心格监督会让网络在中心附近出现大量“高 objectness 但框仍是初始值”的邻格，
    检测框几乎无法匹配 GT；邻域监督让这些格子也能回归出同一个目标。
    """
    targets = []
    for stride in STRIDES:
        grid = INPUT_SIZE // stride
        target = torch.zeros((5 + num_classes, grid, grid), dtype=torch.float32)
        for box, label in zip(boxes, labels):
            width = float(box[2] - box[0])
            height = float(box[3] - box[1])
            scale_index = STRIDES.index(stride)
            if _scale_for_box(width, height) != scale_index:
                continue
            cx = float((box[0] + box[2]) / 2)
            cy = float((box[1] + box[3]) / 2)
            base_ix = int(round(cx * grid - 0.5))
            base_iy = int(round(cy * grid - 0.5))
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    ix = base_ix + ox
                    iy = base_iy + oy
                    if not (0 <= ix < grid and 0 <= iy < grid):
                        continue
                    target[0, iy, ix] = 1.0
                    # 偏移以“格中心”为原点、换算到整图归一化尺度；宽高同样归一化，
                    # 四个通道在同一量纲下参与 Smooth-L1，避免大小目标梯度失衡。
                    target[1, iy, ix] = cx - (ix + 0.5) / grid
                    target[2, iy, ix] = cy - (iy + 0.5) / grid
                    target[3, iy, ix] = width
                    target[4, iy, ix] = height
                    target[5 + int(label), iy, ix] = 1.0
        targets.append(target)
    return targets


def _pack_boxes(pred: Any) -> Any:
    """把 [4, H, W] 原始输出整理成 [H, W, 4]：偏移线性、宽高 sigmoid。

    偏移直接回归“相对格中心的归一化位移”，解码时再乘以网格；线性输出可以表达
    邻域正样本产生的负偏移，不会像 sigmoid 那样被压在 (0, 1) 内。
    """
    return torch.cat([pred[1:3], torch.sigmoid(pred[3:5])], dim=0).permute(1, 2, 0)


def _batch_loss(
    predictions: Sequence[Any],
    targets: Sequence[Sequence[Any]],
) -> Tuple[Any, float, float]:
    object_loss = 0.0
    class_loss = 0.0
    box_loss = 0.0
    positive_count = 0
    batch_size = len(targets)

    for index in range(batch_size):
        for scale_index, target in enumerate(targets[index]):
            pred = predictions[scale_index][index]
            obj_logits = pred[0]
            obj_target = target[0]
            positive = obj_target > 0.5

            # 正负样本分开归一化：合成数据里 1 个正样本对约 500 个负样本，
            # 若直接取全体均值，正样本梯度会被稀释两个数量级。
            scale_loss = 0.0
            if bool(positive.any()):
                scale_loss = scale_loss + functional.binary_cross_entropy_with_logits(
                    obj_logits[positive], torch.ones_like(obj_logits[positive]), reduction="mean"
                )
            negative = ~positive
            if bool(negative.any()):
                scale_loss = scale_loss + functional.binary_cross_entropy_with_logits(
                    obj_logits[negative], torch.zeros_like(obj_logits[negative]), reduction="mean"
                )
            object_loss = object_loss + scale_loss

            if not bool(positive.any()):
                continue
            flat_boxes = _pack_boxes(pred)[positive]
            flat_targets = target[1:5].permute(1, 2, 0)[positive]
            box_loss = box_loss + functional.smooth_l1_loss(flat_boxes, flat_targets, reduction="sum")

            flat_class = pred[5:].permute(1, 2, 0)[positive]
            flat_class_target = target[5:].permute(1, 2, 0)[positive]
            class_loss = class_loss + functional.binary_cross_entropy_with_logits(
                flat_class, flat_class_target, reduction="sum"
            )
            positive_count += int(positive.sum().item())

    object_loss = object_loss / max(1, len(predictions) * batch_size)
    box_loss = box_loss / max(1, positive_count)
    class_loss = class_loss / max(1, positive_count)
    total = object_loss + class_loss + 5.0 * box_loss
    return total, float(box_loss.item()), float(class_loss.item())


# ---------------------------------------------------------------------------
# 数据读取与解码
# ---------------------------------------------------------------------------


def _load_split(
    dataset: BaseDataset, split: str
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray], List[str]]:
    root = dataset_dir(dataset.meta.id)
    classes = list(dataset.meta.class_names) or DEFAULT_CLASSES
    class_index = {name: index for index, name in enumerate(classes)}
    grouped: Dict[str, List[Tuple[List[float], int]]] = {}

    for raw in dataset.samples(split):
        relative = raw.get("path")
        if not relative:
            continue
        boxes_payload = raw.get("boxes")
        if isinstance(boxes_payload, list):
            items = []
            for item in boxes_payload:
                bbox = item.get("bbox") if isinstance(item, dict) else None
                label = item.get("label") if isinstance(item, dict) else None
                index = class_index.get(str(label))
                if bbox is None or len(bbox) != 4 or index is None:
                    continue
                items.append(([float(value) for value in bbox], index))
        else:
            bbox = raw.get("bbox")
            label = raw.get("label")
            index = class_index.get(str(label))
            items = (
                [([float(value) for value in bbox], index)]
                if bbox and len(bbox) == 4 and index is not None
                else []
            )
        if items:
            grouped.setdefault(str(relative), []).extend(items)

    images: List[np.ndarray] = []
    boxes: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    paths: List[str] = []

    for relative, items in grouped.items():
        image_path = root / relative
        if not image_path.exists():
            continue
        try:
            with Image.open(image_path) as handle:
                width, height = handle.size
                resized = handle.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
                array = np.asarray(resized, dtype=np.float32) / 255.0
        except (UnidentifiedImageError, OSError):
            continue
        images.append(array.transpose(2, 0, 1))
        scaled = np.array(
            [
                [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
                for box, _ in items
            ],
            dtype=np.float32,
        )
        boxes.append(np.clip(scaled, 0.0, 1.0))
        labels.append(np.array([label for _, label in items], dtype=np.int64))
        paths.append(relative)

    if not images:
        return (
            np.zeros((0, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32),
            [],
            [],
            [],
        )
    return np.stack(images), boxes, labels, paths


def _normalize(array: np.ndarray) -> Any:
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (torch.from_numpy(array) - mean) / std


def _decode(
    predictions: Sequence[Any],
    conf: float,
    nms_iou: float = 0.2,
) -> List[Tuple[List[float], float, int]]:
    """把单张图的网络输出解码为若干 (xyxy 归一化框, 分数, 类别)。

    邻域正样本会让同一个目标在相邻格上重复输出，评估前必须按类别做 NMS，
    否则每个 GT 只算 1 个 TP、其余 8 个都算 FP，mAP 会被压到 0.2 左右。
    """
    results: List[Tuple[List[float], float, int]] = []
    for pred, stride in zip(predictions, STRIDES):
        obj = torch.sigmoid(pred[0])
        classes = torch.sigmoid(pred[5:])
        box = _pack_boxes(pred)
        grid_size = pred.shape[-1]
        scores, labels = classes.max(dim=0)
        scores = scores * obj
        indices = torch.nonzero(scores >= conf, as_tuple=False)
        for index in indices:
            iy, ix = int(index[0]), int(index[1])
            score = float(scores[iy, ix])
            cx = (ix + 0.5) / grid_size + float(box[iy, ix, 0])
            cy = (iy + 0.5) / grid_size + float(box[iy, ix, 1])
            width = float(box[iy, ix, 2])
            height = float(box[iy, ix, 3])
            results.append(
                (
                    [
                        max(0.0, cx - width / 2),
                        max(0.0, cy - height / 2),
                        min(1.0, cx + width / 2),
                        min(1.0, cy + height / 2),
                    ],
                    score,
                    int(labels[iy, ix]),
                )
            )
    results.sort(key=lambda item: item[1], reverse=True)
    kept: List[Tuple[List[float], float, int]] = []
    for box, score, label in results:
        duplicated = any(
            other_label == label and _iou(box, other_box) >= nms_iou
            for other_box, _other_score, other_label in kept
        )
        if not duplicated:
            kept.append((box, score, label))
    return kept


def _iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    inter_w = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    inter_h = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    intersection = inter_w * inter_h
    union = (
        (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        + (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _greedy_match(
    predictions: Sequence[Tuple[List[float], float, int]],
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    iou_threshold: float,
) -> Tuple[List[Tuple[int, List[float], float, int]], List[bool]]:
    matched = [False] * len(gt_labels)
    pairs: List[Tuple[int, List[float], float, int]] = []
    for box, score, label in predictions:
        best_index = -1
        best_iou = 0.0
        for index, (gt_box, gt_label) in enumerate(zip(gt_boxes, gt_labels)):
            if matched[index] or int(gt_label) != label:
                continue
            value = _iou(box, gt_box)
            if value > best_iou:
                best_iou = value
                best_index = index
        if best_index >= 0 and best_iou >= iou_threshold:
            matched[best_index] = True
            pairs.append((best_index, box, score, label))
    return pairs, matched


def _average_precision(
    predictions_per_image: Sequence[Sequence[Tuple[List[float], float, int]]],
    gt_per_image: Sequence[Tuple[np.ndarray, np.ndarray]],
    class_id: int,
) -> Optional[float]:
    entries: List[Tuple[float, int, List[float]]] = []
    total_gt = 0
    for image_index, (gt_boxes, gt_labels) in enumerate(gt_per_image):
        total_gt += int((gt_labels == class_id).sum())
        for box, score, label in predictions_per_image[image_index]:
            if label == class_id:
                entries.append((score, image_index, box))
    if total_gt == 0:
        return None
    entries.sort(key=lambda item: item[0], reverse=True)

    matched = [set() for _ in gt_per_image]
    true_positive: List[float] = []
    false_positive: List[float] = []
    for _score, image_index, box in entries:
        gt_boxes, gt_labels = gt_per_image[image_index]
        best_index = -1
        best_iou = 0.0
        for index, (gt_box, gt_label) in enumerate(zip(gt_boxes, gt_labels)):
            if int(gt_label) != class_id or index in matched[image_index]:
                continue
            value = _iou(box, gt_box)
            if value > best_iou:
                best_iou = value
                best_index = index
        if best_index >= 0 and best_iou >= IOU_THRESHOLD:
            matched[image_index].add(best_index)
            true_positive.append(1.0)
            false_positive.append(0.0)
        else:
            true_positive.append(0.0)
            false_positive.append(1.0)

    cumulative_tp = np.cumsum(true_positive)
    cumulative_fp = np.cumsum(false_positive)
    recall = cumulative_tp / total_gt
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)

    mrecall = np.concatenate(([0.0], recall, [1.0]))
    mprecision = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(mprecision) - 2, -1, -1):
        mprecision[index] = max(mprecision[index], mprecision[index + 1])
    return float(np.sum((mrecall[1:] - mrecall[:-1]) * mprecision[1:]))


def _metrics(
    predictions_per_image: Sequence[Sequence[Tuple[List[float], float, int]]],
    gt_per_image: Sequence[Tuple[np.ndarray, np.ndarray]],
    classes: Sequence[str],
) -> Dict[str, Any]:
    average_precisions = []
    for class_id in range(len(classes)):
        value = _average_precision(predictions_per_image, gt_per_image, class_id)
        if value is not None:
            average_precisions.append(value)
    map50 = float(np.mean(average_precisions)) if average_precisions else 0.0

    true_positive = 0
    false_positive = 0
    false_negative = 0
    for image_index, (gt_boxes, gt_labels) in enumerate(gt_per_image):
        filtered = [item for item in predictions_per_image[image_index] if item[1] >= CONF_THRESHOLD]
        pairs, matched = _greedy_match(filtered, gt_boxes, gt_labels, IOU_THRESHOLD)
        true_positive += len(pairs)
        false_positive += len(filtered) - len(pairs)
        false_negative += int(len(gt_labels) - sum(matched))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return {
        "map50": map50,
        "precision": precision,
        "recall": recall,
        "predictions": predictions_per_image,
    }


def _confusion(
    predictions_per_image: Sequence[Sequence[Tuple[List[float], float, int]]],
    gt_per_image: Sequence[Tuple[np.ndarray, np.ndarray]],
    num_classes: int,
) -> List[List[int]]:
    matrix = [[0 for _ in range(num_classes + 1)] for _ in range(num_classes + 1)]
    for image_index, (gt_boxes, gt_labels) in enumerate(gt_per_image):
        filtered = [item for item in predictions_per_image[image_index] if item[1] >= CONF_THRESHOLD]
        pairs, matched = _greedy_match(filtered, gt_boxes, gt_labels, IOU_THRESHOLD)
        matched_predictions = set()
        for gt_index, _box, _score, label in pairs:
            matrix[int(gt_labels[gt_index])][label] += 1
            matched_predictions.add((label, _score))
        for index, matched_flag in enumerate(matched):
            if not matched_flag:
                matrix[int(gt_labels[index])][num_classes] += 1
        for box, score, label in filtered:
            if (label, score) not in matched_predictions:
                matrix[num_classes][label] += 1
    return matrix


class YoloLiteHandler(BaseModelHandler):
    """现场训练：从零学习三类几何图形的边界框回归与分类。"""

    def __init__(self, meta: ModelMeta) -> None:
        super().__init__(meta)
        self._cache: Dict[str, Tuple[Any, List[str]]] = {}

    def build(self, **kwargs: Any) -> Any:
        _require_torch()
        return YoloLite(int(kwargs.get("num_classes", len(DEFAULT_CLASSES))))

    def epochs_for(self, hyperparams: Dict[str, Any]) -> int:
        return max(1, min(int(hyperparams.get("epochs", 12)), TRAIN_MAX_EPOCHS))

    def train(
        self,
        dataset: BaseDataset,
        hyperparams: Dict[str, Any],
        emit: Callable[[MetricPoint], None],
    ) -> None:
        _require_torch()
        torch.manual_seed(42)
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

        epochs = max(1, min(int(hyperparams.get("epochs", 12)), TRAIN_MAX_EPOCHS))
        learning_rate = float(hyperparams.get("lr", 0.006))
        batch_size = max(1, int(hyperparams.get("batch_size", 16)))

        train_x, train_boxes, train_labels, _ = _load_split(dataset, "train")
        val_x, val_boxes, val_labels, _ = _load_split(dataset, "test")
        if train_x.shape[0] == 0:
            raise ValueError("数据集缺少训练样本或边界框，请先运行 scripts/prepare_synth_detect.py")

        classes = list(dataset.meta.class_names) or DEFAULT_CLASSES
        net = YoloLite(len(classes))
        optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.0005)
        # 余弦退火：前几轮用较大步长快速学出形状与位置，末段降低步长抑制抖动。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.05
        )

        started = time.monotonic()
        for epoch in range(1, epochs + 1):
            net.train()
            permutation = torch.randperm(train_x.shape[0])
            total_loss = 0.0
            total_box = 0.0
            total_cls = 0.0
            batches = 0

            for offset in range(0, train_x.shape[0], batch_size):
                if time.monotonic() - started > TRAIN_TIMEOUT_SECONDS:
                    raise TimeoutError(f"训练超过 {TRAIN_TIMEOUT_SECONDS} 秒上限，请减少轮数或批大小")
                indices = permutation[offset : offset + batch_size].tolist()
                batch_images = train_x[indices].copy()
                batch_boxes = [train_boxes[index].copy() for index in indices]
                batch_labels = [train_labels[index].copy() for index in indices]

                # 水平翻转增广：图像与框同步镜像
                flip_mask = [torch.rand(1).item() < 0.5 for _ in indices]
                for local, flip in enumerate(flip_mask):
                    if not flip:
                        continue
                    batch_images[local] = batch_images[local][:, :, ::-1].copy()
                    boxes = batch_boxes[local]
                    boxes[:, [0, 2]] = 1.0 - boxes[:, [2, 0]]

                targets = [
                    _encode_targets(boxes, labels, len(classes))
                    for boxes, labels in zip(batch_boxes, batch_labels)
                ]
                inputs = _normalize(batch_images)
                optimizer.zero_grad()
                predictions = net(inputs)
                loss, box_value, cls_value = _batch_loss(predictions, targets)
                loss.backward()
                optimizer.step()

                total_loss += float(loss.item())
                total_box += box_value
                total_cls += cls_value
                batches += 1

            scheduler.step()

            precision = recall = map50 = None
            if val_x.shape[0]:
                net.eval()
                with torch.no_grad():
                    tensor = _normalize(val_x)
                    predictions = net(tensor)
                    per_image = [
                        _decode([pred[index] for pred in predictions], MAP_CONF_FLOOR)
                        for index in range(val_x.shape[0])
                    ]
                    metrics = _metrics(per_image, list(zip(val_boxes, val_labels)), classes)
                    precision = metrics["precision"]
                    recall = metrics["recall"]
                    map50 = metrics["map50"]

            emit(
                MetricPoint(
                    epoch=epoch,
                    loss=round(total_loss / max(batches, 1), 4),
                    loss_box=round(total_box / max(batches, 1), 4),
                    loss_cls=round(total_cls / max(batches, 1), 4),
                    precision=round(precision, 4) if precision is not None else None,
                    recall=round(recall, 4) if recall is not None else None,
                    map50=round(map50, 4) if map50 is not None else None,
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
        test_x, test_boxes, test_labels, paths = _load_split(dataset, "test")
        if test_x.shape[0] == 0:
            raise ValueError("数据集缺少测试样本或边界框，无法评估")

        net.eval()
        with torch.no_grad():
            predictions = net(_normalize(test_x))
            per_image = [
                _decode([pred[index] for pred in predictions], MAP_CONF_FLOOR)
                for index in range(test_x.shape[0])
            ]

        gt_per_image = list(zip(test_boxes, test_labels))
        metrics = _metrics(per_image, gt_per_image, classes)
        matrix = _confusion(per_image, gt_per_image, len(classes))

        error_samples: List[ErrorSample] = []
        for index, (gt_boxes, gt_labels) in enumerate(gt_per_image):
            filtered = [item for item in per_image[index] if item[1] >= CONF_THRESHOLD]
            pairs, matched = _greedy_match(filtered, gt_boxes, gt_labels, IOU_THRESHOLD)
            misses = int(len(gt_labels) - sum(matched))
            extras = len(filtered) - len(pairs)
            if misses == 0 and extras == 0:
                continue
            gt_names = "、".join(classes[int(label)] for label in gt_labels) or "无"
            error_samples.append(
                ErrorSample(
                    dataset_id=dataset.meta.id,
                    index=index,
                    true_label=f"GT {gt_names}",
                    predicted_label=f"漏检 {misses} / 误检 {extras}",
                    url=f"/api/datasets/{dataset.meta.id}/samples/test/{index}/image",
                )
            )
            if len(error_samples) >= ERROR_SAMPLE_LIMIT:
                break

        return EvaluationResult(
            task_id="",
            accuracy=None,
            top5_accuracy=None,
            map50=round(float(metrics["map50"]), 4),
            precision=round(float(metrics["precision"]), 4),
            recall=round(float(metrics["recall"]), 4),
            confusion_matrix=matrix,
            class_names=list(classes) + ["background"],
            error_samples=error_samples,
            embedding=[],
        )


YOLO_TRAINABLE: List[ModelMeta] = [
    ModelMeta(
        id="yolo_head_ft",
        name="YOLO 检测头轻量复刻（现场训练）",
        alias="三尺度单阶段检测头",
        chapter="ch5",
        task="检测",
        level="trainable",
        year=2016,
        venue="CVPR 2016",
        paper_url="https://arxiv.org/abs/1506.02640",
        code_url="https://github.com/ultralytics/ultralytics",
        params="约 51 万（506,024 参数，教学缩小版）",
        innovation="把检测统一成单次前向的网格回归：每个格子直接预测 objectness、框坐标与类别，用多尺度特征处理不同大小目标，再以 NMS 去重。",
        structure_note="stride 8/16/32 的三尺度卷积特征图（24×24 / 12×12 / 6×6），每格 1 个锚点；中心格 3×3 邻域作正样本，损失 = objectness BCE + 类别 BCE + 5×Smooth-L1 框回归，输入 192×192、输出 3 类。",
        pros=["结构与 YOLO 同源，能直观看到多尺度网格与框回归", "CPU 约 90 秒收敛，mAP 曲线与 P/R 指标可现场演示"],
        cons=["只支持 3 类合成图形，不能直接用于真实场景", "单锚点设计对密集小目标不友好，需要更多先验框"],
        datasets=["synth_detect"],
        hyperparams=_hyperparams(),
        preprocess=_PREPROCESS,
        metrics=[
            MetricEntry(name="COCO mAP@0.5", value=0.571, note="YOLO11n 官方权重，640×640，COCO val"),
            MetricEntry(name="参数量", value=2620000, note="YOLO11n 官方约 262 万"),
        ],
        implemented=True,
    ),
]


def build_handlers() -> List[BaseModelHandler]:
    return [YoloLiteHandler(meta) for meta in YOLO_TRAINABLE]
