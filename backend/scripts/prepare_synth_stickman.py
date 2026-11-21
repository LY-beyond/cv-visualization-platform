"""生成合成火柴人关键点数据集 synth_stickman。

用于 heatmap CNN 的关键点回归现场训练（非 MoveNet 复现）：
- 128×128 RGB 图像，浅色背景 + 轻微噪声；
- 5 个关键点：头、左手、右手、左脚、右脚；
- 每个点附带 32×32 高斯热图，存为 npz（键 heat，形状 5×32×32）；
- 训练 800 张、测试 200 张，训练与测试使用不同随机种子。

用法（在 backend 目录下）：
    .venv\\Scripts\\python.exe scripts\\prepare_synth_stickman.py
"""

import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parents[1]
TARGET = BASE_DIR / "storage" / "datasets" / "synth_stickman"

SIZE = 128
HEAT = 32
TRAIN_COUNT = 800
TEST_COUNT = 200
SEED = 2027

KEYPOINT_NAMES = ["head", "left_hand", "right_hand", "left_foot", "right_foot"]

BACKGROUNDS = [(238, 242, 247), (244, 240, 232), (233, 241, 236), (241, 236, 244)]
FIGURE_COLORS = [(45, 55, 72), (30, 64, 110), (90, 45, 35), (35, 90, 60)]


def _background(rng: random.Random) -> Image.Image:
    top = np.array(rng.choice(BACKGROUNDS), dtype=np.float32)
    bottom = np.clip(top - rng.randint(6, 22), 0, 255)
    rows = np.linspace(0, 1, SIZE, dtype=np.float32).reshape(SIZE, 1, 1)
    canvas = top.reshape(1, 1, 3) * (1 - rows) + bottom.reshape(1, 1, 3) * rows
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 3.0, (SIZE, SIZE, 3))
    return Image.fromarray(np.clip(canvas + noise, 0, 255).astype(np.uint8), mode="RGB")


def _gaussian(cx: float, cy: float, sigma: float = 1.3) -> np.ndarray:
    ys, xs = np.mgrid[0:HEAT, 0:HEAT]
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2)).astype(np.float32)


def _draw_figure(rng: random.Random) -> tuple[Image.Image, list[tuple[float, float]], np.ndarray]:
    image = _background(rng)
    draw = ImageDraw.Draw(image)
    color = rng.choice(FIGURE_COLORS)
    width = rng.randint(3, 5)

    cx = rng.uniform(56, 72)
    cy = rng.uniform(60, 72)
    scale = rng.uniform(0.9, 1.15)
    torso = 30 * scale

    head = (cx, cy - torso * 0.78)
    neck = (cx, cy - torso * 0.52)
    hip = (cx, cy + torso * 0.2)
    radius = 8 * scale

    draw.line([neck, hip], fill=color, width=width)
    draw.ellipse([head[0] - radius, head[1] - radius, head[0] + radius, head[1] + radius], outline=color, width=width)

    points: list[tuple[float, float]] = [head]
    for side in (-1, 1):
        shoulder = (cx + side * rng.uniform(8, 12), neck[1] + rng.uniform(2, 5))
        elbow = (
            shoulder[0] + side * rng.uniform(9, 17),
            shoulder[1] + rng.uniform(8, 16),
        )
        hand = (
            elbow[0] + side * rng.uniform(-2, 10),
            elbow[1] + rng.uniform(10, 18),
        )
        draw.line([neck, shoulder], fill=color, width=width)
        draw.line([shoulder, elbow], fill=color, width=width)
        draw.line([elbow, hand], fill=color, width=width)
        draw.ellipse([hand[0] - 2.2, hand[1] - 2.2, hand[0] + 2.2, hand[1] + 2.2], fill=color)
        points.append(hand)

    for side in (-1, 1):
        knee = (
            hip[0] + side * rng.uniform(5, 12),
            hip[1] + rng.uniform(13, 20),
        )
        foot = (
            knee[0] + side * rng.uniform(-4, 8),
            knee[1] + rng.uniform(14, 20),
        )
        draw.line([hip, knee], fill=color, width=width)
        draw.line([knee, foot], fill=color, width=width)
        draw.ellipse([foot[0] - 2.4, foot[1] - 2.4, foot[0] + 2.4, foot[1] + 2.4], fill=color)
        points.append(foot)

    heat = np.stack([
        _gaussian(
            max(0.0, min(HEAT - 1.0, x / SIZE * HEAT)),
            max(0.0, min(HEAT - 1.0, y / SIZE * HEAT)),
        )
        for x, y in points
    ])
    return image, points, heat


def _export(split: str, count: int, seed: int) -> list[dict]:
    image_dir = TARGET / "images"
    heat_dir = TARGET / "heat"
    image_dir.mkdir(parents=True, exist_ok=True)
    heat_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    records = []
    for index in range(count):
        image, points, heat = _draw_figure(rng)
        name = f"{split}_{index:04d}"
        image.save(image_dir / f"{name}.png")
        np.savez_compressed(heat_dir / f"{name}.npz", heat=heat)
        records.append(
            {
                "path": f"images/{name}.png",
                "heat": f"heat/{name}.npz",
                "label": 0,
                "keypoints": [
                    [round(x / SIZE, 5), round(y / SIZE, 5), 1.0] for x, y in points
                ],
            }
        )
    return records


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_id": "synth_stickman",
        "class_names": KEYPOINT_NAMES,
        "image_size": SIZE,
        "heat_size": HEAT,
        "splits": {
            "train": _export("train", TRAIN_COUNT, SEED),
            "test": _export("test", TEST_COUNT, SEED + 1),
        },
    }
    (TARGET / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"synth_stickman 生成完成：训练 {TRAIN_COUNT} 张，测试 {TEST_COUNT} 张，"
        f"关键点 {len(KEYPOINT_NAMES)} 个"
    )


if __name__ == "__main__":
    main()
