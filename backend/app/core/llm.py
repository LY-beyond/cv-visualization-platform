"""OpenAI 兼容 Chat Completions 客户端（仅用于学习助手的讲解稿生成）。

不引入额外依赖：使用标准库 urllib 在子线程中发起请求。
未配置密钥、网络异常或返回异常时统一抛出 LLMUnavailableError，
由接口层回退到前端传入的离线讲解稿。
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
from typing import Dict, List

from app.core.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT_SECONDS
from app.core.exceptions import AppError

logger = logging.getLogger(__name__)


class LLMUnavailableError(AppError):
    """大模型未配置或调用失败，可安全回退离线规则。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503, code=50300)


def is_configured() -> bool:
    return bool(LLM_API_KEY and LLM_BASE_URL and LLM_MODEL)


def _post(payload: Dict) -> Dict:
    url = f"{LLM_BASE_URL.rstrip('/')}/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LLM_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = str((body.get("error") or {}).get("message") or body)[:200]
        except Exception:  # pragma: no cover - 错误体非 JSON 时忽略
            detail = exc.reason or ""
        raise LLMUnavailableError(f"大模型接口返回 {exc.code}：{detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMUnavailableError(f"无法连接大模型接口：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise LLMUnavailableError("大模型返回内容不是合法 JSON") from exc


async def generate(system_prompt: str, user_prompt: str) -> str:
    """调用 Chat Completions 并返回纯文本；失败时抛出 LLMUnavailableError。"""
    if not is_configured():
        raise LLMUnavailableError("未配置在线大模型（需要 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL）")

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.5,
        "max_tokens": 900,
        "stream": False,
    }
    body = await asyncio.to_thread(_post, payload)
    choices: List = body.get("choices") or []
    content = None
    if choices:
        content = (choices[0].get("message") or {}).get("content")
    text = str(content or "").strip()
    if not text:
        raise LLMUnavailableError("大模型返回空内容")
    logger.info("讲解稿已由在线大模型生成：model=%s chars=%d", LLM_MODEL, len(text))
    return text
