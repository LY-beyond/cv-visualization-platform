"""集中配置：路径、跨域、训练上限等，避免散落硬编码。"""

import os
from pathlib import Path
from typing import List

# backend/ 目录
BASE_DIR = Path(__file__).resolve().parents[2]

# 可选读取 backend/.env，便于本地配置大模型密钥而不污染环境变量
try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except Exception:  # pragma: no cover - dotenv 缺失或文件不可读时忽略
    pass

APP_NAME = "计算机视觉交互式教学可视化平台"
APP_VERSION = "0.1.0"
API_PREFIX = "/api"

# 存储目录：内置样本、预训练权重/历史、结果缓存、静态素材
STORAGE_DIR = BASE_DIR / "storage"
DATASETS_DIR = STORAGE_DIR / "datasets"
ASSETS_DIR = STORAGE_DIR / "assets"
RESULTS_DIR = STORAGE_DIR / "results"
PRETRAIN_DIR = BASE_DIR / "pretrain"

# 允许的前端开发地址
CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# 现场训练保护上限（普通 CPU 主机）
TRAIN_MAX_EPOCHS = 20
TRAIN_TIMEOUT_SECONDS = 300
TRAIN_MAX_SAMPLES = 5000

# 上传图片限制
UPLOAD_MAX_MB = 10

# 在线大模型（OpenAI 兼容 Chat Completions），仅用于生成讲解稿
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


LLM_TIMEOUT_SECONDS = _env_int("LLM_TIMEOUT_SECONDS", 40)

# 可选视觉模型：未配置 LLM_VISION_MODEL 时截图多模态自动降级为纯文本
LLM_VISION_BASE_URL = os.getenv("LLM_VISION_BASE_URL", "").strip() or LLM_BASE_URL
LLM_VISION_API_KEY = os.getenv("LLM_VISION_API_KEY", "").strip() or LLM_API_KEY
LLM_VISION_MODEL = os.getenv("LLM_VISION_MODEL", "").strip()
