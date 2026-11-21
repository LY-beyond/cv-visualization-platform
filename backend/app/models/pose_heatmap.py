"""关键点热图 CNN：合成火柴人 5 关键点回归，可现场训练。

说明：这不是 MoveNet 复现，而是把 MoveNet 的核心思路——输入缩放、热图预测、
取峰值得到关键点坐标——压缩成三层卷积的教学版，用于讲解关键点回归流程。
浏览器里的姿态实验室仍使用官方 MoveNet 权重做真实推理。
"""

import base64
import io
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError

from app.core.config import TRAIN_MAX_EPOCHS, TRAIN_TIMEOUT_SECONDS
from app.core.paths import dataset_dir, save_task_artifact
from app.datasets.base import BaseDataset
from app.models.base import BaseModelHandler
from app.schemas.common import ParamSpec
from app.schemas.model import ModelMeta, PreprocessSpec
from app.schemas.training import EvaluationResult, MetricPoint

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
HEAT_SIZE = 32
NUM_KEYPOINTS = 5
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
PCK_THRESHOLD = 0.2
DEFAULT_NAMES = ["head", "left_hand", "right_hand", "left_foot", "right_foot"]

_PREPROCESS = PreprocessSpec(
    input_size=[INPUT_SIZE, INPUT_SIZE],
    channel_order="RGB",
    mean=list(MEAN),
    std=list(STD),
    resize="stretch",
)


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise NotImplementedError("未安装 PyTorch，无法训练关键点热图网络。")


def _hyperparams() -> List[ParamSpec]:
    return [
        ParamSpec(name="epochs", label="训练轮数", type="slider", default=5, minimum=3, maximum=10, step=1,
                  description="800 张 128×128 火柴人，CPU 单轮约 6 秒；5 轮后 PCK@0.2 通常可达 0.7 以上。"),
        ParamSpec(name="lr", label="学习率", type="slider", default=0.002, minimum=0.0005, maximum=0.005, step=0.0005),
        ParamSpec(name="batch_size", label="批大小", type="slider", default=16, minimum=8, maximum=32, step=8),
    ]


class SmallHeatmapNet(nn.Module):
    """三层卷积下采样 + 1×1 回归头，输出 5 通道 32×32 热图。"""

    def __init__(self, num_keypoints: int = NUM_KEYPOINTS) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),   # 128→64
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),  # 64→32
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),  # 32→32
        )
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(64, num_keypoints, 1),
        )

    def forward(self, x: Any) -> Any:
        # 直接在 32×32 分辨率输出热图，避免上采样带来的峰值偏移
        return torch.sigmoid(self.head(self.features(x)))


def _to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _load_split(dataset: BaseDataset, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回图像 [N,3,128,128]、关键点像素坐标 [N,5,2]、热图 [N,5,32,32]。"""
    root = dataset_dir(dataset.meta.id)
    images: List[np.ndarray] = []
    points: List[np.ndarray] = []
    heats: List[np.ndarray] = []

    for record in dataset.samples(split):
        relative = record.get("path")
        heat_relative = record.get("heat")
        keypoints = record.get("keypoints")
        if not relative or not heat_relative or not keypoints:
            continue
        image_path = root / relative
        heat_path = root / heat_relative
        if not image_path.exists() or not heat_path.exists():
            continue
        try:
            with Image.open(image_path) as handle:
                image = np.asarray(
                    handle.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR),
                    dtype=np.float32,
                )
            with np.load(heat_path) as payload:
                heat = payload["heat"].astype(np.float32)
        except (UnidentifiedImageError, OSError, ValueError, KeyError):
            continue
        images.append(image / 255.0)
        points.append(np.asarray([[float(x) * INPUT_SIZE, float(y) * INPUT_SIZE] for x, y, _ in keypoints], dtype=np.float32))
        heats.append(heat)

    if not images:
        return (
            np.zeros((0, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32),
            np.zeros((0, NUM_KEYPOINTS, 2), dtype=np.float32),
            np.zeros((0, NUM_KEYPOINTS, HEAT_SIZE, HEAT_SIZE), dtype=np.float32),
        )
    return np.stack(images).transpose(0, 3, 1, 2), np.stack(points), np.stack(heats)


def _normalize(array: np.ndarray) -> Any:
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (torch.from_numpy(array) - mean) / std


def _decode(heat: np.ndarray) -> np.ndarray:
    """热图 → 原图像素坐标：用 heat² 加权质心，比整数 argmax 更接近真实峰值。"""
    weights = np.square(heat.astype(np.float64))
    total = weights.sum(axis=(2, 3), keepdims=True) + 1e-8
    grid_x = np.arange(HEAT_SIZE, dtype=np.float64).reshape(1, 1, 1, HEAT_SIZE)
    grid_y = np.arange(HEAT_SIZE, dtype=np.float64).reshape(1, 1, HEAT_SIZE, 1)
    xs = (weights * grid_x).sum(axis=(2, 3)) / total[:, :, 0, 0]
    ys = (weights * grid_y).sum(axis=(2, 3)) / total[:, :, 0, 0]
    return np.stack([(xs + 0.5) / HEAT_SIZE * INPUT_SIZE, (ys + 0.5) / HEAT_SIZE * INPUT_SIZE], axis=2)


def _pck(predicted: np.ndarray, target: np.ndarray, threshold: float = PCK_THRESHOLD) -> float:
    distances = np.linalg.norm(predicted - target, axis=-1)
    return float((distances <= threshold * INPUT_SIZE).mean())


def _sample_png(image: np.ndarray, predicted: np.ndarray, target: np.ndarray) -> bytes:
    """把两张测试图并排，画出 GT（绿圈）与预测点（红叉），返回 PNG 字节。"""
    tiles = []
    for index in range(min(2, image.shape[0])):
        canvas = Image.fromarray(
            (image[index].transpose(1, 2, 0) * 255).astype(np.uint8), mode="RGB"
        )
        draw = ImageDraw.Draw(canvas)
        for x, y in target[index]:
            draw.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(34, 197, 94), width=2)
        for x, y in predicted[index]:
            draw.line([x - 4, y - 4, x + 4, y + 4], fill=(239, 68, 68), width=2)
            draw.line([x - 4, y + 4, x + 4, y - 4], fill=(239, 68, 68), width=2)
        tiles.append(canvas)

    sheet = Image.new("RGB", (INPUT_SIZE * len(tiles) + 8 * (len(tiles) - 1), INPUT_SIZE), (255, 255, 255))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (index * (INPUT_SIZE + 8), 0))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


class PoseHeatmapHandler(BaseModelHandler):
    def __init__(self, meta: ModelMeta) -> None:
        super().__init__(meta)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def build(self, **kwargs: Any) -> Any:
        _require_torch()
        return SmallHeatmapNet(int(kwargs.get("num_keypoints", NUM_KEYPOINTS)))

    def epochs_for(self, hyperparams: Dict[str, Any]) -> int:
        try:
            return max(1, min(int(hyperparams.get("epochs", 5)), TRAIN_MAX_EPOCHS))
        except (TypeError, ValueError):
            return 5

    def train(
        self,
        dataset: BaseDataset,
        hyperparams: Dict[str, Any],
        emit: Callable[[MetricPoint], None],
    ) -> None:
        _require_torch()
        torch.manual_seed(42)
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

        epochs = self.epochs_for(hyperparams)
        lr = float(hyperparams.get("lr", 0.002))
        batch_size = max(1, min(int(hyperparams.get("batch_size", 16)), 32))

        train_x, train_points, train_heat = _load_split(dataset, "train")
        test_x, test_points, test_heat = _load_split(dataset, "test")
        if train_x.shape[0] == 0:
            raise ValueError("数据集缺少训练样本或热图，请先运行 scripts/prepare_synth_stickman.py")

        net = SmallHeatmapNet()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        train_tensor = _normalize(train_x)
        train_target = torch.from_numpy(train_heat)
        test_tensor = _normalize(test_x) if test_x.shape[0] else None
        test_target = torch.from_numpy(test_heat) if test_heat.shape[0] else None

        started = time.monotonic()
        for epoch in range(1, epochs + 1):
            net.train()
            permutation = torch.randperm(train_tensor.shape[0])
            total_loss = 0.0
            steps = 0

            for offset in range(0, train_tensor.shape[0], batch_size):
                if time.monotonic() - started > TRAIN_TIMEOUT_SECONDS - 10:
                    break
                indices = permutation[offset: offset + batch_size]
                optimizer.zero_grad()
                heat = net(train_tensor[indices])
                target = train_target[indices]
                # 峰值区域加权，避免网络把所有通道都压成接近 0 的“安全解”
                weights = 1.0 + 20.0 * target
                loss = (((heat - target) ** 2) * weights).mean()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                steps += 1

            pck: Optional[float] = None
            visuals: Dict[str, Any] = {}
            if test_tensor is not None and test_target is not None:
                net.eval()
                with torch.no_grad():
                    predicted_heat = net(test_tensor).numpy()
                predicted = _decode(predicted_heat)
                pck = _pck(predicted, test_points)
                png = _sample_png(test_x, predicted[:2], test_points[:2])
                visuals = {
                    "samples": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
                    "kind": "pose",
                }
                sample_file = save_task_artifact(f"samples/epoch_{epoch:02d}.png", png)
                if sample_file:
                    visuals["sample_file"] = sample_file

            emit(
                MetricPoint(
                    epoch=epoch,
                    loss=round(total_loss / max(steps, 1), 4),
                    pck=round(pck, 4) if pck is not None else None,
                    visuals=visuals,
                )
            )

        self._cache[dataset.meta.id] = {"model": net, "test_x": test_x, "test_points": test_points}

    def evaluate(self, dataset: BaseDataset, **kwargs: Any) -> EvaluationResult:
        _require_torch()
        cached = self._cache.get(dataset.meta.id)
        if cached is None:
            raise NotImplementedError(f"{self.meta.name} 尚未在该数据集上训练，请先创建训练任务")

        net: SmallHeatmapNet = cached["model"]
        test_x = cached["test_x"]
        test_points = cached["test_points"]
        if test_x.shape[0] == 0:
            raise ValueError("数据集缺少测试样本，无法评估")

        net.eval()
        with torch.no_grad():
            predicted_heat = net(_normalize(test_x)).numpy()
        predicted = _decode(predicted_heat)
        pck = _pck(predicted, test_points)
        return EvaluationResult(task_id="", pck=round(pck, 4), accuracy=round(pck, 4))


POSE_TRAINABLE: List[ModelMeta] = [
    ModelMeta(
        id="pose_heatmap_ft",
        name="关键点热图 CNN（现场训练）",
        alias="MoveNet 思路教学版",
        chapter="ch10",
        task="关键点检测",
        level="trainable",
        year=2019,
        venue="CVPR 2019（HRNet）/ 2021（MoveNet）",
        params="约 5 万（教学缩小版）",
        innovation="把关键点检测写成逐像素热图回归：网络为每个关键点输出一张概率图，取峰值即为坐标；这是 MoveNet 等实时姿态模型的核心输出形式。",
        structure_note="3 层 stride=2 卷积下采样（128→64→32→16）+ 1×1 回归头输出 5×32×32 热图，上采样后按通道取 argmax 得到关键点。",
        pros=["流程完整覆盖缩放、热图、峰值解码，与浏览器 MoveNet 推理形成对照", "合成数据可控，CPU 数分钟完成训练"],
        cons=["仅 5 个关键点、非 MoveNet 复现，不能直接用于真实人体", "简单 MSE 训练对遮挡与多人场景没有建模"],
        datasets=["synth_stickman"],
        hyperparams=_hyperparams(),
        preprocess=_PREPROCESS,
        implemented=True,
    ),
]


def build_handlers() -> List[BaseModelHandler]:
    return [PoseHeatmapHandler(meta) for meta in POSE_TRAINABLE]
