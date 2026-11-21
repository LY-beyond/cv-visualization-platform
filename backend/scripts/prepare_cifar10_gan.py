"""基于 CIFAR-10 子集生成 DCGAN 训练集 cifar10_gan。

做法：
- 读取 storage/datasets/cifar10_subset 的 manifest，把 64×64 图像缩放为 32×32；
- 通过水平翻转、平移与亮度扰动增广到 8000 张训练、1000 张测试；
- 输出 32×32 PNG 与 manifest，供 DCGAN 现场训练与逐轮样本回放。

用法（在 backend 目录下）：
    .venv\\Scripts\\python.exe scripts\\prepare_cifar10_gan.py
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
SOURCE = BASE_DIR / "storage" / "datasets" / "cifar10_subset"
TARGET = BASE_DIR / "storage" / "datasets" / "cifar10_gan"

SIZE = 32
TRAIN_COUNT = 8000
TEST_COUNT = 1000
SEED = 2028


def _load_source() -> tuple[list[np.ndarray], list[int]]:
    manifest_path = SOURCE / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit("缺少 cifar10_subset，请先运行 scripts/prepare_datasets.py")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    images: list[np.ndarray] = []
    labels: list[int] = []
    for split in ("train", "test"):
        for record in payload.get("splits", {}).get(split, []):
            relative = record.get("path")
            label = record.get("label")
            if not relative or not isinstance(label, int):
                continue
            path = SOURCE / relative
            if not path.exists():
                continue
            with Image.open(path) as handle:
                array = np.asarray(
                    handle.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR),
                    dtype=np.uint8,
                )
            images.append(array)
            labels.append(label)
    if not images:
        raise SystemExit("cifar10_subset 没有可用图像")
    return images, labels


def _augment(image: np.ndarray, index: int) -> Image.Image:
    rng = np.random.default_rng(SEED + index)
    array = image.astype(np.float32)
    if index % 2 == 1:
        array = array[:, ::-1, :]
    shift_x = int(rng.integers(-2, 3))
    shift_y = int(rng.integers(-2, 3))
    array = np.roll(np.roll(array, shift_x, axis=1), shift_y, axis=0)
    gain = float(rng.uniform(0.82, 1.18)) if index % 5 == 0 else 1.0
    offset = float(rng.uniform(-12, 12)) if index % 7 == 0 else 0.0
    array = np.clip(array * gain + offset, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _export(split: str, count: int, images: list[np.ndarray], labels: list[int], offset: int) -> list[dict]:
    directory = TARGET / "images"
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(count):
        source_index = (index + offset) % len(images)
        name = f"{split}_{index:05d}.png"
        _augment(images[source_index], index + offset).save(directory / name)
        records.append({"path": f"images/{name}", "label": labels[source_index]})
    return records


def main() -> None:
    images, labels = _load_source()
    TARGET.mkdir(parents=True, exist_ok=True)

    source_manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    class_names = source_manifest.get("class_names") or [str(i) for i in range(10)]

    train = _export("train", TRAIN_COUNT, images, labels, offset=0)
    test = _export("test", TEST_COUNT, images, labels, offset=len(images) // 2)
    Image.fromarray(images[0], mode="RGB").save(TARGET / "example.png")

    manifest = {
        "dataset_id": "cifar10_gan",
        "class_names": class_names,
        "image_size": SIZE,
        "source_note": "由 cifar10_subset 缩放至 32×32 并做翻转/平移/亮度增广",
        "splits": {"train": train, "test": test},
    }
    (TARGET / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"cifar10_gan 生成完成：训练 {len(train)} 张，测试 {len(test)} 张")


if __name__ == "__main__":
    main()
