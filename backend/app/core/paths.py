"""统一路径工具，避免在业务代码中硬编码分隔符。"""

from contextvars import ContextVar, Token
from pathlib import Path
from typing import Optional

from app.core.config import ASSETS_DIR, DATASETS_DIR, PRETRAIN_DIR, RESULTS_DIR, STORAGE_DIR

# 训练线程内标记当前任务，Handler 无需额外参数即可把样例产物写进自己的结果目录
_CURRENT_TASK: ContextVar[Optional[str]] = ContextVar("current_train_task", default=None)


def ensure_directories() -> None:
    """启动时确保运行期目录存在。"""
    for directory in (STORAGE_DIR, DATASETS_DIR, ASSETS_DIR, RESULTS_DIR, PRETRAIN_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def dataset_dir(dataset_id: str) -> Path:
    return DATASETS_DIR / dataset_id


def dataset_manifest(dataset_id: str) -> Path:
    return dataset_dir(dataset_id) / "manifest.json"


def result_dir(task_id: str) -> Path:
    path = RESULTS_DIR / task_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def bind_current_task(task_id: str) -> Token:
    """在训练线程内绑定当前任务 ID。"""
    return _CURRENT_TASK.set(task_id)


def unbind_current_task(token: Token) -> None:
    _CURRENT_TASK.reset(token)


def save_task_artifact(relative_path: str, payload: bytes) -> Optional[str]:
    """把产物写进当前任务的结果目录，返回相对路径（未绑定任务时返回 None）。

    relative_path 使用正斜杠，例如 `samples/epoch_02.png`，与
    `/api/training/tasks/{task_id}/artifacts/{path}` 路由直接对应。
    """
    task_id = _CURRENT_TASK.get()
    if not task_id:
        return None
    path = result_dir(task_id) / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return relative_path


def pretrain_dir(model_id: str) -> Path:
    return PRETRAIN_DIR / model_id


def resolve_storage_path(relative_path: str) -> Path:
    """把注册表中的相对资源路径解析为绝对路径，并阻止越界访问。"""
    candidate = (STORAGE_DIR / relative_path).resolve()
    if not str(candidate).startswith(str(STORAGE_DIR.resolve())):
        raise ValueError(f"非法的资源路径: {relative_path}")
    return candidate
