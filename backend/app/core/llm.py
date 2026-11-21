"""OpenAI 兼容 Chat Completions 客户端。

- 文本模型：学习助手的默认对话与讲解稿；
- 视觉模型：可选，支持把页面截图作为多模态输入。
全部使用标准库 urllib，不引入额外依赖。未配置、网络异常或返回异常时
统一抛出 LLMUnavailableError，由接口层回退离线答案。
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

from app.core.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TIMEOUT_SECONDS,
    LLM_VISION_API_KEY,
    LLM_VISION_BASE_URL,
    LLM_VISION_MODEL,
)
from app.core.exceptions import AppError

logger = logging.getLogger(__name__)


class LLMUnavailableError(AppError):
    """大模型未配置或调用失败，可安全回退离线规则。"""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503, code=50300)


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    api_key: str
    model: str


def text_endpoint() -> Endpoint:
    return Endpoint(LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)


def vision_endpoint() -> Optional[Endpoint]:
    """视觉模型未单独配置时返回 None，调用方自动退化为纯文本。"""
    if not LLM_VISION_MODEL:
        return None
    return Endpoint(LLM_VISION_BASE_URL, LLM_VISION_API_KEY, LLM_VISION_MODEL)


def is_configured() -> bool:
    return bool(LLM_API_KEY and LLM_BASE_URL and LLM_MODEL)


def vision_configured() -> bool:
    endpoint = vision_endpoint()
    return bool(endpoint and endpoint.api_key and endpoint.base_url)


def _describe_http_error(exc: urllib.error.HTTPError) -> str:
    detail = ""
    try:
        body = json.loads(exc.read().decode("utf-8"))
        detail = str((body.get("error") or {}).get("message") or body)[:200]
    except Exception:  # pragma: no cover - 错误体非 JSON 时忽略
        detail = str(exc.reason or "")
    hint = ""
    if exc.code == 401:
        hint = "（API Key 无效或已过期）"
    elif exc.code == 402:
        hint = "（账户余额不足）"
    elif exc.code == 404:
        hint = "（接口地址或模型名不存在）"
    elif exc.code == 429:
        hint = "（请求过于频繁或额度受限）"
    return f"大模型接口返回 {exc.code}：{detail}{hint}"


def _open(endpoint: Endpoint, payload: Dict[str, Any]):
    url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {endpoint.api_key}",
            "Accept": "text/event-stream, application/json",
        },
        method="POST",
    )
    try:
        return urllib.request.urlopen(request, timeout=LLM_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as exc:
        raise LLMUnavailableError(_describe_http_error(exc)) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMUnavailableError(f"无法连接大模型接口：{exc}") from exc


def _payload(endpoint: Endpoint, messages: List[Dict[str, Any]], stream: bool,
             temperature: float, max_tokens: int) -> Dict[str, Any]:
    return {
        "model": endpoint.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }


async def complete(endpoint: Endpoint, messages: List[Dict[str, Any]],
                   temperature: float = 0.5, max_tokens: int = 900) -> str:
    """一次性返回完整回答。"""
    if not endpoint.api_key or not endpoint.base_url or not endpoint.model:
        raise LLMUnavailableError("未配置在线大模型（需要接口地址、API Key 与模型名）")

    body = await asyncio.to_thread(_complete_sync, endpoint, messages, temperature, max_tokens)
    choices = body.get("choices") or []
    content = (choices[0].get("message") or {}).get("content") if choices else None
    text = str(content or "").strip()
    if not text:
        raise LLMUnavailableError("大模型返回空内容")
    return text


def _complete_sync(endpoint: Endpoint, messages: List[Dict[str, Any]],
                   temperature: float, max_tokens: int) -> Dict[str, Any]:
    payload = _payload(endpoint, messages, False, temperature, max_tokens)
    try:
        with _open(endpoint, payload) as response:
            return json.loads(response.read().decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise LLMUnavailableError("大模型返回内容不是合法 JSON") from exc


async def stream_chat(endpoint: Endpoint, messages: List[Dict[str, Any]],
                      temperature: float = 0.3, max_tokens: int = 1200) -> AsyncIterator[str]:
    """流式返回增量文本；异常通过 LLMUnavailableError 抛出。"""
    if not endpoint.api_key or not endpoint.base_url or not endpoint.model:
        raise LLMUnavailableError("未配置在线大模型（需要接口地址、API Key 与模型名）")

    queue: "asyncio.Queue[Any]" = asyncio.Queue()
    loop = asyncio.get_running_loop()
    payload = _payload(endpoint, messages, True, temperature, max_tokens)

    def worker() -> None:
        try:
            with _open(endpoint, payload) as response:
                for raw in response:
                    line = raw.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if data_text == "[DONE]":
                        break
                    try:
                        data = json.loads(data_text)
                    except json.JSONDecodeError:
                        continue
                    choices = data.get("choices") or []
                    delta = (choices[0].get("delta") or {}) if choices else {}
                    content = delta.get("content")
                    if content:
                        loop.call_soon_threadsafe(queue.put_nowait, str(content))
        except LLMUnavailableError as exc:
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        except Exception as exc:  # pragma: no cover - 流读取异常
            loop.call_soon_threadsafe(queue.put_nowait, LLMUnavailableError(f"大模型流式调用失败：{exc}"))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        item = await queue.get()
        if item is None:
            return
        if isinstance(item, Exception):
            raise item
        yield item
