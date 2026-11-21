"""生成 cifar10_text_pairs 图文对数据集（用于 CLIP 双塔现场训练）。

做法：复用已有的 cifar10_subset 图片，按原相对路径复制到新数据集目录，并在
manifest 的每条记录上补充 class_name 与 text（按 4 个 CLIP prompt 模板轮换）。
训练/测试各取每类 200/50 张，与 cifar10_subset 一致。

运行：python -m scripts.prepare_cifar10_text_pairs
"""

import json
import shutil
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = BASE_DIR / "storage" / "datasets" / "cifar10_subset"
TARGET_DIR = BASE_DIR / "storage" / "datasets" / "cifar10_text_pairs"

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
TEMPLATES = [
    "a photo of a {label}",
    "an image of {label}",
    "a close-up photo of {label}",
    "a visual scene containing {label}",
]
SPLIT_LIMITS = {"train": 200, "test": 50}


def main() -> None:
    source_manifest = json.loads((SOURCE_DIR / "manifest.json").read_text(encoding="utf-8"))
    target_splits = {}

    for split, per_class in SPLIT_LIMITS.items():
        counts: Counter = Counter()
        records = []
        for item in source_manifest.get("splits", {}).get(split, []):
            label = item.get("label")
            relative = item.get("path")
            if not isinstance(label, int) or not relative or label >= len(CLASSES):
                continue
            if counts[label] >= per_class:
                continue
            source = SOURCE_DIR / relative
            if not source.exists():
                continue
            target = TARGET_DIR / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

            template = TEMPLATES[counts[label] % len(TEMPLATES)]
            class_name = CLASSES[label]
            records.append(
                {
                    "path": relative,
                    "label": label,
                    "class_name": class_name,
                    "text": template.replace("{label}", class_name),
                }
            )
            counts[label] += 1
        target_splits[split] = records
        print(f"{split}: {len(records)} 条，覆盖 {len(counts)} 类")

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_id": "cifar10_text_pairs",
        "class_names": CLASSES,
        "splits": target_splits,
    }
    (TARGET_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已写入 {TARGET_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
