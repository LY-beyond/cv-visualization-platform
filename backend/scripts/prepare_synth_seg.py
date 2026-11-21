"""生成合成几何图形分割数据集 synth_shapes_seg。

用于 SegFormer 轻量分割模型的现场训练：
- 5 类：背景 / 圆形 / 矩形 / 三角形 / 条纹；
- 256×256 RGB 图像 + 同名单通道掩码（像素值即类别索引）；
- 训练 160 张、测试 40 张，随机形状数量、大小、颜色与位置。

用法（在 backend 目录下）：
    .venv\\Scripts\\python.exe scripts\\prepare_synth_seg.py
"""

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
TARGET = BASE_DIR / "storage" / "datasets" / "synth_shapes_seg"

SIZE = 256
TRAIN_COUNT = 160
TEST_COUNT = 40
SEED = 2026

CLASS_NAMES = ["background", "circle", "square", "triangle", "stripe"]
SHAPE_COLORS = [
    (236, 72, 153),
    (34, 197, 94),
    (59, 130, 246),
    (249, 115, 22),
]


def background(rng: random.Random) -> Image.Image:
    """浅色渐变背景 + 轻微噪声，模拟真实场景的非均匀底图。"""
    top = np.array([rng.randint(205, 240), rng.randint(210, 245), rng.randint(215, 250)], dtype=np.float32)
    bottom = np.clip(top - rng.randint(10, 40), 0, 255)
    rows = np.linspace(0, 1, SIZE, dtype=np.float32).reshape(SIZE, 1, 1)
    canvas = top.reshape(1, 1, 3) * (1 - rows) + bottom.reshape(1, 1, 3) * rows
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 3.5, (SIZE, SIZE, 3))
    return Image.fromarray(np.clip(canvas + noise, 0, 255).astype(np.uint8), mode="RGB")


def draw_scene(rng: random.Random) -> tuple[Image.Image, Image.Image]:
    image = background(rng)
    mask = Image.new("L", (SIZE, SIZE), 0)
    draw_image = ImageDraw.Draw(image)
    draw_mask = ImageDraw.Draw(mask)

    count = rng.randint(1, 2)
    placed: list[tuple[float, float, float]] = []
    attempts = 0
    while len(placed) < count and attempts < 60:
        attempts += 1
        kind = rng.choice([1, 2, 3, 4])
        radius = rng.randint(30, 62)
        cx = rng.randint(radius + 10, SIZE - radius - 10)
        cy = rng.randint(radius + 10, SIZE - radius - 10)
        # 形状之间留出空隙，避免遮挡造成掩码与图像不一致
        if any((cx - px) ** 2 + (cy - py) ** 2 < (radius + pr + 16) ** 2 for px, py, pr in placed):
            continue
        placed.append((cx, cy, float(radius)))
        color = rng.choice(SHAPE_COLORS)

        if kind == 1:
            box = [cx - radius, cy - radius, cx + radius, cy + radius]
            draw_image.ellipse(box, fill=color)
            draw_mask.ellipse(box, fill=1)
        elif kind == 2:
            half = radius
            box = [cx - half, cy - half, cx + half, cy + half]
            draw_image.rectangle(box, fill=color)
            draw_mask.rectangle(box, fill=2)
        elif kind == 3:
            points = [
                (cx, cy - radius),
                (cx - radius, cy + radius),
                (cx + radius, cy + radius),
            ]
            draw_image.polygon(points, fill=color)
            draw_mask.polygon(points, fill=3)
        else:
            # 倾斜条纹块：粗平行线组成，mask 中统一标为 stripe
            angle = rng.uniform(-0.6, 0.6)
            half = radius
            for offset in range(-half, half, 12):
                dx = math.cos(angle) * half
                dy = math.sin(angle) * half
                x0 = cx + offset * math.cos(angle + math.pi / 2) - dx
                y0 = cy + offset * math.sin(angle + math.pi / 2) - dy
                x1 = x0 + 2 * dx
                y1 = y0 + 2 * dy
                draw_image.line([x0, y0, x1, y1], fill=color, width=7)
                draw_mask.line([x0, y0, x1, y1], fill=4, width=7)

    return image, mask


def export_split(split: str, count: int, rng: random.Random) -> list[dict]:
    image_dir = TARGET / "images"
    mask_dir = TARGET / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for index in range(count):
        image, mask = draw_scene(rng)
        name = f"{split}_{index:03d}.png"
        image.save(image_dir / name)
        mask.save(mask_dir / name)
        records.append(
            {
                "path": f"images/{name}",
                "mask": f"masks/{name}",
                "label": rng.randint(0, len(CLASS_NAMES) - 1),
            }
        )
    return records


def main() -> None:
    rng = random.Random(SEED)
    manifest = {
        "dataset_id": "synth_shapes_seg",
        "class_names": CLASS_NAMES,
        "splits": {
            "train": export_split("train", TRAIN_COUNT, rng),
            "test": export_split("test", TEST_COUNT, rng),
        },
    }
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"synth_shapes_seg 生成完成：训练 {len(manifest['splits']['train'])} 张，"
        f"测试 {len(manifest['splits']['test'])} 张"
    )


if __name__ == "__main__":
    main()
