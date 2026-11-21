"""生成 synth_detect 合成检测数据集（320×320，3 类，含边界框标注）。

图形与背景随机组合，保证框不重叠，用于 YOLO 检测头的现场训练与 mAP 曲线演示。
运行：python -m scripts.prepare_synth_detect
"""

import json
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 320
TRAIN_COUNT = 640
TEST_COUNT = 160
SEED = 2026
CLASSES = ["circle", "square", "triangle"]
ROOT = Path(__file__).resolve().parents[1] / "storage" / "datasets" / "synth_detect"

BACKGROUNDS = [
    (242, 244, 248), (235, 240, 246), (248, 242, 235), (238, 246, 240),
    (246, 238, 244), (233, 238, 242), (250, 246, 236), (240, 236, 246),
]
PALETTE = [
    (37, 99, 235), (220, 38, 38), (22, 163, 74), (217, 119, 6),
    (147, 51, 234), (8, 145, 178), (219, 39, 119), (101, 163, 13),
]


def _overlap(a: List[int], b: List[int], gap: int = 10) -> bool:
    return not (
        a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1]
    )


def _sample_shapes(rng: random.Random) -> Tuple[List[Tuple[str, List[int], tuple]], List[List[int]]]:
    shapes: List[Tuple[str, List[int], tuple]] = []
    boxes: List[List[int]] = []
    target = rng.choice([1, 2, 2, 3])
    for _ in range(target):
        for _attempt in range(60):
            kind = rng.choice(CLASSES)
            color = rng.choice(PALETTE)
            if kind == "circle":
                radius = rng.randint(22, 46)
                width = height = radius * 2
            elif kind == "square":
                width = rng.randint(44, 88)
                height = width
            else:
                width = rng.randint(48, 92)
                height = rng.randint(44, 86)
            x = rng.randint(14, SIZE - width - 14)
            y = rng.randint(14, SIZE - height - 14)
            box = [x, y, x + width, y + height]
            if any(_overlap(box, other) for other in boxes):
                continue
            shapes.append((kind, box, color))
            boxes.append(box)
            break
    return shapes, boxes


def _render(rng: random.Random, shapes, background) -> Image.Image:
    canvas = Image.new("RGB", (SIZE, SIZE), background)
    draw = ImageDraw.Draw(canvas)
    for kind, box, color in shapes:
        x1, y1, x2, y2 = box
        if kind == "circle":
            draw.ellipse(box, fill=color)
            draw.ellipse(
                [x1 + 6, y1 + 6, x2 - 6, y2 - 6],
                outline=tuple(min(255, channel + 28) for channel in color),
                width=3,
            )
        elif kind == "square":
            draw.rectangle(box, fill=color)
            draw.rectangle([x1 + 5, y1 + 5, x2 - 5, y2 - 5], outline=(255, 255, 255), width=2)
        else:
            points = [((x1 + x2) // 2, y1), (x1, y2), (x2, y2)]
            draw.polygon(points, fill=color)
            draw.line(points + [points[0]], fill=(255, 255, 255), width=2)
    # 轻微模糊与噪声，避免模型只记住纯色边缘
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0, 0.8)))
    array = np.asarray(canvas, dtype=np.int16)
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(0, 7), array.shape)
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array)


def _build_split(name: str, count: int, rng: random.Random) -> List[dict]:
    directory = ROOT / "images" / name
    directory.mkdir(parents=True, exist_ok=True)
    samples: List[dict] = []
    for index in range(count):
        shapes, boxes = _sample_shapes(rng)
        image = _render(rng, shapes, rng.choice(BACKGROUNDS))
        relative = f"images/{name}/{index:04d}.png"
        image.save(ROOT / relative)
        samples.append(
            {
                "path": relative,
                "boxes": [
                    {"label": kind, "bbox": box}
                    for (kind, _box, _color), box in zip(shapes, boxes)
                ],
            }
        )
    return samples


def main() -> None:
    rng = random.Random(SEED)
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_id": "synth_detect",
        "version": 1,
        "classes": CLASSES,
        "image_size": [SIZE, SIZE],
        "splits": {
            "train": _build_split("train", TRAIN_COUNT, rng),
            "test": _build_split("test", TEST_COUNT, rng),
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(
        f"synth_detect: train {TRAIN_COUNT} images / {sum(len(item['boxes']) for item in manifest['splits']['train'])} boxes, "
        f"test {TEST_COUNT} images / {sum(len(item['boxes']) for item in manifest['splits']['test'])} boxes -> {ROOT}"
    )


if __name__ == "__main__":
    main()
