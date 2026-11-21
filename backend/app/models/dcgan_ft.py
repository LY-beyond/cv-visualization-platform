"""DCGAN 现场训练：4 层转置卷积生成器 + 4 层卷积判别器，输出逐轮样本网格。

说明：
- 结构遵循 DCGAN：G 用四层转置卷积从 2×2 逐步放大到 32×32，D 用 stride=2 卷积
  逐级下采样后输出真假 logits；使用 BatchNorm 与 LeakyReLU；
- 课堂 CPU 上把训练样本限制在 5000 张、默认 10 轮、批大小 32（每轮更新更多），
  约 5–6 分钟完成；
- 每轮把 16 张固定潜变量生成的图像拼成 4×4 网格，以 data URL 随指标推送，
  前端训练页可直接回放，不依赖额外的静态文件路由。
"""

import base64
import io
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.core.config import TRAIN_MAX_EPOCHS
from app.core.paths import dataset_dir, save_task_artifact
from app.datasets.base import BaseDataset
from app.models.base import BaseModelHandler
from app.schemas.common import ParamSpec
from app.schemas.model import ModelMeta, PreprocessSpec
from app.schemas.training import MetricPoint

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

IMAGE_SIZE = 32
LATENT_DIM = 64
MAX_TRAIN_SAMPLES = 5000
SAMPLE_GRID = 4
PREVIEW_UPSCALE = 4
# batch 32 时每轮更新次数翻倍、单轮更慢；GAN 单独放宽上限，保证 10 轮能完整跑完
GAN_TIMEOUT_SECONDS = 480

_PREPROCESS = PreprocessSpec(
    input_size=[IMAGE_SIZE, IMAGE_SIZE],
    channel_order="RGB",
    mean=[0.5, 0.5, 0.5],
    std=[0.5, 0.5, 0.5],
    resize="stretch",
)


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise NotImplementedError("未安装 PyTorch，无法训练 DCGAN。")


def _hyperparams() -> List[ParamSpec]:
    return [
        ParamSpec(name="epochs", label="训练轮数", type="slider", default=10, minimum=5, maximum=15, step=1,
                  description="5000 张 32×32 CIFAR-10，CPU 单轮约 35–40 秒；10 轮后可见粗略类别轮廓。"),
        ParamSpec(name="lr", label="学习率", type="slider", default=0.0002, minimum=0.0001, maximum=0.0005, step=0.00005),
        ParamSpec(name="batch_size", label="批大小", type="slider", default=32, minimum=32, maximum=64, step=32,
                  description="批越小每轮参数更新越多，10 轮内的轮廓通常更明显，但单步更慢。"),
    ]


class Generator(nn.Module):
    """latent 64 → 2×2×256 → 4 → 8 → 16 → 32，四层转置卷积。"""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.project = nn.Linear(latent_dim, 256 * 2 * 2)
        self.net = nn.Sequential(
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(True),  # 2→4
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),    # 4→8
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(True),     # 8→16
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.BatchNorm2d(16), nn.ReLU(True),     # 16→32
            nn.Conv2d(16, 3, 3, 1, 1), nn.Tanh(),
        )

    def forward(self, z: Any) -> Any:
        x = self.project(z).view(z.shape[0], 256, 2, 2)
        return self.net(x)


class Discriminator(nn.Module):
    """32 → 16 → 8 → 4 → 2，四层卷积后输出真假 logit。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),   # 32→16
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True),   # 16→8
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),  # 8→4
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2, inplace=True),  # 4→2
            nn.Conv2d(256, 1, 2, 1, 0),
        )

    def forward(self, x: Any) -> Any:
        return self.net(x).view(-1)


def _load_images(dataset: BaseDataset) -> np.ndarray:
    root = dataset_dir(dataset.meta.id)
    images: List[np.ndarray] = []
    for record in dataset.samples("train"):
        relative = record.get("path")
        if not relative:
            continue
        path = root / relative
        if not path.exists():
            continue
        try:
            with Image.open(path) as handle:
                array = np.asarray(
                    handle.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR),
                    dtype=np.uint8,
                )
        except (UnidentifiedImageError, OSError):
            continue
        images.append(array)
        if len(images) >= MAX_TRAIN_SAMPLES:
            break
    if not images:
        raise ValueError("数据集缺少训练图像，请先运行 scripts/prepare_cifar10_gan.py")
    return np.stack(images)


def _to_tensor(images: np.ndarray) -> Any:
    array = images.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(array).permute(0, 3, 1, 2)


def _grid_png(images: np.ndarray) -> bytes:
    """把 [-1,1] 的 16×3×32×32 张量拼成 4×4 网格并放大，返回 PNG 字节。"""
    array = np.clip((images + 1.0) * 127.5, 0, 255).astype(np.uint8)
    cell = IMAGE_SIZE * PREVIEW_UPSCALE
    sheet = Image.new("RGB", (cell * SAMPLE_GRID, cell * SAMPLE_GRID), (255, 255, 255))
    for index in range(min(SAMPLE_GRID * SAMPLE_GRID, array.shape[0])):
        tile = Image.fromarray(array[index].transpose(1, 2, 0), mode="RGB").resize(
            (cell, cell), Image.BICUBIC
        )
        row, column = divmod(index, SAMPLE_GRID)
        sheet.paste(tile, (column * cell, row * cell))
    buffer = io.BytesIO()
    sheet.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _grad_norm(weight: Any) -> float:
    """反向传播后该层权重的梯度范数，用于训练页的“梯度条”。"""
    if weight.grad is None:
        return 0.0
    return float(weight.grad.norm())


def _weight_heatmap(weight: Any, side: int = 8) -> List[List[float]]:
    """首层卷积各输出通道权重绝对值的均值，线性降采样成 side×side 热力图。

    学生能直观看到“哪些卷积核在这一轮变化最大”，属于教学用的粗粒度权重可视化。
    """
    magnitude = weight.detach().abs().mean(dim=(1, 2, 3)).cpu().numpy()
    if magnitude.size == 0:
        return []
    positions = np.linspace(0, magnitude.size - 1, side * side)
    grid = np.interp(positions, np.arange(magnitude.size), magnitude).reshape(side, side)
    # 用极差拉伸对比度，避免各通道幅值相近时整张热力图看起来是一片同色
    span = float(grid.max() - grid.min()) or 1.0
    return np.round((grid - grid.min()) / span, 3).tolist()


class DcganHandler(BaseModelHandler):
    def __init__(self, meta: ModelMeta) -> None:
        super().__init__(meta)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def build(self, **kwargs: Any) -> Any:
        _require_torch()
        return Generator(int(kwargs.get("latent_dim", LATENT_DIM)))

    def epochs_for(self, hyperparams: Dict[str, Any]) -> int:
        try:
            return max(1, min(int(hyperparams.get("epochs", 10)), TRAIN_MAX_EPOCHS))
        except (TypeError, ValueError):
            return 10

    def train(
        self,
        dataset: BaseDataset,
        hyperparams: Dict[str, Any],
        emit: Callable[[MetricPoint], None],
    ) -> None:
        _require_torch()
        torch.manual_seed(42)
        np.random.seed(42)
        torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

        epochs = self.epochs_for(hyperparams)
        lr = float(hyperparams.get("lr", 0.0002))
        batch_size = max(8, min(int(hyperparams.get("batch_size", 32)), 64))

        data = _to_tensor(_load_images(dataset))
        sample_count = int(data.shape[0])

        generator = Generator()
        discriminator = Discriminator()
        optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
        optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
        # 最小二乘 GAN 目标：比原始 BCE 在短轮次 CPU 训练中更稳定，梯度不易饱和
        criterion = nn.MSELoss()

        fixed_noise = torch.randn(SAMPLE_GRID * SAMPLE_GRID, LATENT_DIM)
        real_label = 1.0
        fake_label = 0.0
        started = time.monotonic()

        for epoch in range(1, epochs + 1):
            generator.train()
            discriminator.train()
            permutation = torch.randperm(sample_count)
            total_g = 0.0
            total_d = 0.0
            total_real = 0.0
            total_fake = 0.0
            steps = 0
            total_grad_g = 0.0
            total_grad_d = 0.0

            for offset in range(0, sample_count, batch_size):
                if time.monotonic() - started > GAN_TIMEOUT_SECONDS - 20:
                    break
                real = data[permutation[offset: offset + batch_size]]
                if real.shape[0] < 4:
                    continue
                size = real.shape[0]

                # ---- 判别器：真假两路 ----
                noise = torch.randn(size, LATENT_DIM)
                fake = generator(noise)
                real_logits = discriminator(real)
                fake_logits = discriminator(fake.detach())
                loss_d = 0.5 * (
                    criterion(real_logits, torch.full_like(real_logits, real_label))
                    + criterion(fake_logits, torch.full_like(fake_logits, fake_label))
                )
                optimizer_d.zero_grad()
                loss_d.backward()
                grad_d = _grad_norm(discriminator.net[0].weight)
                optimizer_d.step()

                # ---- 生成器：每个 D 步更新两次，避免判别器过早占优 ----
                loss_g = torch.zeros(())
                for _ in range(2):
                    noise = torch.randn(size, LATENT_DIM)
                    fake = generator(noise)
                    fake_logits = discriminator(fake)
                    loss_g = criterion(fake_logits, torch.full_like(fake_logits, real_label))
                    optimizer_g.zero_grad()
                    loss_g.backward()
                    grad_g = _grad_norm(generator.net[2].weight)
                    optimizer_g.step()

                total_d += float(loss_d.item())
                total_g += float(loss_g.item())
                total_grad_d += grad_d
                total_grad_g += grad_g
                total_real += float(torch.sigmoid(real_logits).mean().item())
                total_fake += float(torch.sigmoid(fake_logits).mean().item())
                steps += 1

            generator.eval()
            with torch.no_grad():
                preview = generator(fixed_noise).numpy()
            generator.train()

            png = _grid_png(preview)
            visuals: Dict[str, Any] = {
                "samples": _data_url(png),
                "kind": "gan",
                # 同时落盘到结果目录，便于对照文档中的 samples/epoch_XX.png
                "weight_g": _weight_heatmap(generator.net[2].weight),
                "weight_d": _weight_heatmap(discriminator.net[0].weight),
                "grad_g": round(total_grad_g / max(steps, 1), 4),
                "grad_d": round(total_grad_d / max(steps, 1), 4),
            }
            sample_file = save_task_artifact(f"samples/epoch_{epoch:02d}.png", png)
            if sample_file:
                visuals["sample_file"] = sample_file

            emit(
                MetricPoint(
                    epoch=epoch,
                    loss=round(total_g / max(steps, 1), 4),
                    loss_g=round(total_g / max(steps, 1), 4),
                    loss_d=round(total_d / max(steps, 1), 4),
                    d_real=round(total_real / max(steps, 1), 4),
                    d_fake=round(total_fake / max(steps, 1), 4),
                    visuals=visuals,
                )
            )

        generator.eval()
        self._cache[dataset.meta.id] = {
            "generator": generator,
            "noise": fixed_noise,
            "images": data[:200],
        }


DCGAN_TRAINABLE: List[ModelMeta] = [
    ModelMeta(
        id="dcgan_ft",
        name="DCGAN 生成对抗网络（现场训练）",
        alias="深度卷积生成对抗网络",
        chapter="ch11",
        task="图像生成",
        level="trainable",
        year=2015,
        venue="ICLR 2016",
        paper_url="https://arxiv.org/abs/1511.06434",
        code_url="https://github.com/Newmu/dcgan_code",
        params="约 146 万（G+D）",
        innovation="用转置卷积把低维潜变量逐步放大成图像，并用卷积判别器与之对抗；去掉全连接层后训练更稳定，是生成模型从实验室走向可视化的关键结构。",
        structure_note="G：Linear(64→2×2×256) + 四层转置卷积（256→128→64→32→16）+ 3 通道 3×3 卷积 Tanh；D：四层 stride=2 卷积（3→32→64→128→256）+ 1×1 输出真假 logit。",
        pros=["结构对称、生成过程可逐层可视化", "CIFAR-10 上 CPU 数分钟可看到粗略轮廓"],
        cons=["小样本短训练只能得到模糊轮廓", "GAN 训练不稳定，loss 曲线不是单调下降"],
        datasets=["cifar10_gan"],
        hyperparams=_hyperparams(),
        preprocess=_PREPROCESS,
        implemented=True,
    ),
]


def build_handlers() -> List[BaseModelHandler]:
    return [DcganHandler(meta) for meta in DCGAN_TRAINABLE]
