"""轻量 DDPM 现场训练：64×64 合成几何图形、Tiny U-Net 与 DDIM 逐轮采样。

训练使用标准噪声预测（epsilon-prediction）MSE；验证集固定图像、时间步和噪声，
因此 val_loss 可直接比较。采样始终从同一批高斯噪声出发，便于观察去噪网络的真实变化。
"""

import base64
import io
import math
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw

from app.core.config import TRAIN_MAX_EPOCHS, TRAIN_TIMEOUT_SECONDS
from app.core.paths import save_task_artifact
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

IMAGE_SIZE = 64
IMAGE_CHANNELS = 3
DEFAULT_EPOCHS = 8
DEFAULT_TIMESTEPS = 200
DDIM_STEPS = 50
TRAIN_SAMPLES = 512
VAL_SAMPLES = 64
SAMPLE_GRID = 4
PREVIEW_UPSCALE = 4
SAMPLE_SEED = 2024

_PREPROCESS = PreprocessSpec(
    input_size=[IMAGE_SIZE, IMAGE_SIZE],
    channel_order="RGB",
    mean=[0.5, 0.5, 0.5],
    std=[0.5, 0.5, 0.5],
    resize="stretch",
)


def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise NotImplementedError("未安装 PyTorch，无法训练轻量 DDPM。")


def _hyperparams() -> List[ParamSpec]:
    return [
        ParamSpec(
            name="epochs", label="训练轮数", type="slider", default=DEFAULT_EPOCHS,
            minimum=2, maximum=20, step=1,
            description="512 张内存合成图形；默认 8 轮，每轮保存固定噪声的 4×4 采样网格。",
        ),
        ParamSpec(
            name="batch_size", label="批大小", type="slider", default=32,
            minimum=8, maximum=64, step=8,
        ),
        ParamSpec(
            name="lr", label="学习率", type="slider", default=0.001,
            minimum=0.0001, maximum=0.003, step=0.0001,
        ),
        ParamSpec(
            name="T", label="扩散步数 T", type="slider", default=DEFAULT_TIMESTEPS,
            minimum=50, maximum=400, step=50,
            description="训练使用完整线性 β 调度；采样默认以 DDIM 跳步为 50 步。",
        ),
        ParamSpec(
            name="sample_every", label="采样间隔", type="slider", default=1,
            minimum=1, maximum=5, step=1,
            description="每隔多少轮执行一次 50 步 DDIM 采样并保存 PNG。",
        ),
    ]


def _make_shapes(count: int, seed: int) -> Any:
    """确定性生成 [N,3,64,64] 的 [-1,1] 图形，无需磁盘 manifest。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE]
    palette = np.asarray([
        (0.95, 0.25, 0.25), (0.20, 0.85, 0.45), (0.25, 0.50, 0.98),
        (0.95, 0.80, 0.20), (0.80, 0.35, 0.90),
    ], dtype=np.float32)
    images: List[np.ndarray] = []

    for _ in range(count):
        background = rng.uniform(0.03, 0.16, size=(3, 1, 1))
        image = np.broadcast_to(background, (3, IMAGE_SIZE, IMAGE_SIZE)).copy()
        radius = int(rng.integers(10, 20))
        center_x = int(rng.integers(radius, IMAGE_SIZE - radius))
        center_y = int(rng.integers(radius, IMAGE_SIZE - radius))
        shape = int(rng.integers(0, 3))

        if shape == 0:
            mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius ** 2
        elif shape == 1:
            half_w = int(rng.integers(radius - 3, radius + 3))
            half_h = int(rng.integers(radius - 3, radius + 3))
            mask = (np.abs(xx - center_x) <= half_w) & (np.abs(yy - center_y) <= half_h)
        else:
            mask_image = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
            ImageDraw.Draw(mask_image).polygon(
                [(center_x, center_y - radius), (center_x - radius, center_y + radius),
                 (center_x + radius, center_y + radius)],
                fill=255,
            )
            mask = np.asarray(mask_image) > 0

        color = palette[int(rng.integers(0, len(palette)))]
        color = np.clip(color + rng.normal(0.0, 0.04, size=3), 0.1, 1.0)
        image[:, mask] = color[:, None]
        images.append(image.astype(np.float32))

    array = np.stack(images).astype(np.float32)
    return torch.from_numpy(array * 2.0 - 1.0)


class SinusoidalTimeEmbedding(nn.Module):
    """把整数时间步映射成正弦/余弦向量。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: Any) -> Any:
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = timesteps.float()[:, None] * frequencies[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class ResidualBlock(nn.Module):
    """带时间嵌入投影的 GroupNorm 残差卷积块。"""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: Any, time_embedding: Any) -> Any:
        hidden = self.conv1(functional.silu(self.norm1(x)))
        hidden = hidden + self.time_proj(functional.silu(time_embedding))[:, :, None, None]
        hidden = self.conv2(functional.silu(self.norm2(hidden)))
        return hidden + self.shortcut(x)


class TinyUNet(nn.Module):
    """64→32→16 两级下采样 U-Net，通道规模为 32/64/128。"""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        time_dim = base_channels * 4
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.stem = nn.Conv2d(IMAGE_CHANNELS, base_channels, 3, 1, 1)
        self.enc0 = ResidualBlock(base_channels, base_channels, time_dim)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 3, 2, 1)
        self.enc1 = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 3, 2, 1)
        self.mid = ResidualBlock(base_channels * 4, base_channels * 4, time_dim)
        self.up1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1)
        self.dec1 = ResidualBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up2 = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1)
        self.dec2 = ResidualBlock(base_channels * 2, base_channels, time_dim)
        self.out = nn.Sequential(
            nn.GroupNorm(8, base_channels), nn.SiLU(),
            nn.Conv2d(base_channels, IMAGE_CHANNELS, 3, 1, 1),
        )

    def forward(self, x: Any, timesteps: Any) -> Any:
        embedding = self.time_embedding(timesteps)
        skip0 = self.enc0(self.stem(x), embedding)
        skip1 = self.enc1(self.down1(skip0), embedding)
        hidden = self.mid(self.down2(skip1), embedding)
        hidden = self.dec1(torch.cat([self.up1(hidden), skip1], dim=1), embedding)
        hidden = self.dec2(torch.cat([self.up2(hidden), skip0], dim=1), embedding)
        return self.out(hidden)


class TinyDDPM(nn.Module):
    """线性 β 调度的 epsilon 预测 DDPM，并提供确定性 DDIM 反向链。"""

    def __init__(self, timesteps: int = DEFAULT_TIMESTEPS) -> None:
        super().__init__()
        self.timesteps = max(2, int(timesteps))
        self.network = TinyUNet()
        betas = torch.linspace(1e-4, 0.02, self.timesteps, dtype=torch.float32)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def forward(self, x: Any, timesteps: Any) -> Any:
        return self.network(x, timesteps)

    def q_sample(self, clean: Any, timesteps: Any, noise: Any) -> Any:
        """前向加噪：x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon。"""
        shape = (-1, 1, 1, 1)
        return (
            self.sqrt_alpha_bars[timesteps].view(shape) * clean
            + self.sqrt_one_minus_alpha_bars[timesteps].view(shape) * noise
        )

    @torch.no_grad()
    def sample(
        self,
        batch_size: int = SAMPLE_GRID * SAMPLE_GRID,
        sample_steps: int = DDIM_STEPS,
        seed: int = SAMPLE_SEED,
        noise: Optional[Any] = None,
    ) -> Any:
        """从纯噪声走完整 DDIM 反向链；eta=0，固定噪声时结果可复现。"""
        device = self.betas.device
        if noise is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
            sample = torch.randn(
                (batch_size, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE),
                generator=generator, device=device,
            )
        else:
            sample = noise.to(device=device, dtype=self.betas.dtype).clone()
            batch_size = int(sample.shape[0])

        was_training = self.training
        self.eval()
        steps = max(1, min(int(sample_steps), self.timesteps))
        time_steps = torch.linspace(
            self.timesteps - 1, 0, steps, dtype=torch.float32,
        ).round().to(torch.long).tolist()

        for index, step in enumerate(time_steps):
            current_t = torch.full((batch_size,), step, device=device, dtype=torch.long)
            epsilon = self(sample, current_t)
            alpha_bar = self.alpha_bars[step]
            next_step = time_steps[index + 1] if index + 1 < len(time_steps) else -1
            alpha_bar_prev = (
                self.alpha_bars[next_step] if next_step >= 0 else torch.ones_like(alpha_bar)
            )
            predicted_clean = (
                sample - torch.sqrt(1.0 - alpha_bar) * epsilon
            ) / torch.sqrt(alpha_bar)
            predicted_clean = predicted_clean.clamp(-1.0, 1.0)
            # DDIM eta=0：没有额外随机项，便于逐轮比较同一批初始噪声
            sample = (
                torch.sqrt(alpha_bar_prev) * predicted_clean
                + torch.sqrt(1.0 - alpha_bar_prev) * epsilon
            )

        if was_training:
            self.train()
        return sample.clamp(-1.0, 1.0)


def _validation_loss(model: Any, noisy: Any, timesteps: Any, noise: Any) -> float:
    """固定验证噪声上的 epsilon-MSE，避免随机采样导致曲线无意义抖动。"""
    total = 0.0
    model.eval()
    with torch.no_grad():
        for offset in range(0, noisy.shape[0], 32):
            chunk = slice(offset, offset + 32)
            predicted = model(noisy[chunk], timesteps[chunk])
            total += float(functional.mse_loss(predicted, noise[chunk], reduction="sum").item())
    return total / float(noise.numel())


def _grid_png(images: Any) -> bytes:
    """把 [-1,1] 的 16×3×64×64 张量拼成 4×4 网格并放大。"""
    array = images.detach().cpu().numpy()
    array = np.clip((array + 1.0) * 127.5, 0, 255).astype(np.uint8)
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


class DiffusionTinyHandler(BaseModelHandler):
    def build(self, **kwargs: Any) -> Any:
        _require_torch()
        return TinyDDPM(int(kwargs.get("T", DEFAULT_TIMESTEPS)))

    def epochs_for(self, hyperparams: Dict[str, Any]) -> int:
        try:
            return max(1, min(int(hyperparams.get("epochs", DEFAULT_EPOCHS)), TRAIN_MAX_EPOCHS))
        except (TypeError, ValueError):
            return DEFAULT_EPOCHS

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
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)

        epochs = self.epochs_for(hyperparams)
        lr = float(hyperparams.get("lr", 0.001))
        batch_size = max(8, min(int(hyperparams.get("batch_size", 32)), 64))
        timesteps = max(50, min(int(hyperparams.get("T", DEFAULT_TIMESTEPS)), 400))
        sample_every = max(1, min(int(hyperparams.get("sample_every", 1)), 5))

        train_x = _make_shapes(TRAIN_SAMPLES, seed=100).to(device)
        val_x = _make_shapes(VAL_SAMPLES, seed=200).to(device)
        model = TinyDDPM(timesteps).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # 验证三元组在训练前固定，val_loss 始终是同一批 epsilon 预测误差
        val_generator = torch.Generator().manual_seed(300)
        val_t = torch.randint(0, timesteps, (VAL_SAMPLES,), generator=val_generator).to(device)
        val_noise = torch.randn(val_x.shape, generator=val_generator).to(device)
        val_noisy = model.q_sample(val_x, val_t, val_noise)
        fixed_noise = torch.randn(
            (SAMPLE_GRID * SAMPLE_GRID, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE),
            generator=torch.Generator().manual_seed(SAMPLE_SEED),
        ).to(device)

        started = time.monotonic()
        for epoch in range(1, epochs + 1):
            model.train()
            permutation = torch.randperm(train_x.shape[0], device=device)
            total_loss = 0.0
            seen = 0
            timed_out = False

            for offset in range(0, train_x.shape[0], batch_size):
                # 与现有 Handler 一致，在批次边界响应训练超时，避免无限后台任务
                if time.monotonic() - started > TRAIN_TIMEOUT_SECONDS - 30:
                    timed_out = True
                    break
                indices = permutation[offset: offset + batch_size]
                clean = train_x[indices]
                current_t = torch.randint(0, timesteps, (clean.shape[0],), device=device)
                noise = torch.randn_like(clean)
                noisy = model.q_sample(clean, current_t, noise)

                optimizer.zero_grad()
                loss = functional.mse_loss(model(noisy, current_t), noise)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * clean.shape[0]
                seen += int(clean.shape[0])

            if seen == 0:
                break
            val_loss = _validation_loss(model, val_noisy, val_t, val_noise)
            visuals: Dict[str, Any] = {
                "kind": "diffusion", "T": timesteps, "sample_every": sample_every,
            }
            if epoch % sample_every == 0 and not timed_out:
                sample_started = time.monotonic()
                preview = model.sample(noise=fixed_noise)
                visuals["sample_seconds"] = round(time.monotonic() - sample_started, 3)
                visuals["sample_steps"] = min(DDIM_STEPS, timesteps)
                png = _grid_png(preview)
                visuals["samples"] = _data_url(png)
                sample_file = save_task_artifact(f"samples/epoch_{epoch:02d}.png", png)
                if sample_file:
                    visuals["sample_file"] = sample_file

            emit(
                MetricPoint(
                    epoch=epoch,
                    loss=round(total_loss / seen, 6),
                    val_loss=round(val_loss, 6),
                    visuals=visuals,
                )
            )
            if timed_out:
                break


DIFFUSION_TRAINABLE: List[ModelMeta] = [
    ModelMeta(
        id="diffusion_tiny_ft",
        name="轻量 DDPM 扩散模型（现场训练）",
        alias="Tiny DDPM",
        chapter="ch11",
        task="图像生成",
        level="trainable",
        year=2020,
        venue="NeurIPS 2020",
        paper_url="https://arxiv.org/abs/2006.11239",
        code_url="https://github.com/hojonathanho/diffusion",
        params="约 87 万（Tiny U-Net）",
        innovation="以标准前向加噪和 epsilon 预测 MSE 训练小型 U-Net，并用固定初始噪声展示 DDIM 反向去噪过程。",
        structure_note="64×64 RGB；正弦时间嵌入；32/64/128 通道两级下采样与上采样，GroupNorm 残差块；T=200 线性 β，50 步 DDIM 采样。",
        pros=["真实优化 DDPM 噪声预测目标", "固定验证噪声可比较 loss，逐轮样本可复现回放", "自动使用 CUDA，无 GPU 时可在 CPU 短时演示"],
        cons=["合成图形分布简单，不代表自然图像生成质量", "短训练仅用于观察形状与颜色逐渐形成"],
        datasets=["synth_shapes_diffusion"],
        hyperparams=_hyperparams(),
        preprocess=_PREPROCESS,
        implemented=True,
    ),
]


def build_handlers() -> List[BaseModelHandler]:
    return [DiffusionTinyHandler(meta) for meta in DIFFUSION_TRAINABLE]
