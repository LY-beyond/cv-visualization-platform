"""学习助手接口：讲解稿优先调用在线大模型，失败时自动回退离线草稿。"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter

from app.core import llm
from app.core.config import LLM_MODEL
from app.core.response import ApiResponse, ok
from app.schemas.assistant import AssistantStep, ScriptRequest, ScriptResponse

router = APIRouter(prefix="/assistant", tags=["学习助手"])
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是一名计算机视觉课程的助教，擅长把算法原理、参数设置与运行结果讲清楚。"
    "请根据用户提供的真实参数、指标和步骤，生成一段可直接用于课堂演示的中文讲解稿。"
    "要求：口语化、逻辑连贯，分为 4~6 个自然段，总字数 350~600；"
    "必须引用给出的真实数字，不得编造未提供的数值、类别或结论；"
    "不要输出 Markdown 标题、表格或代码块，不要输出思考过程，只输出讲解稿正文。"
)


def _format_steps(steps: list[AssistantStep]) -> str:
    lines = []
    for index, step in enumerate(steps, start=1):
        title = step.title or "步骤"
        detail = step.description or ""
        lines.append(f"{index}. {title}：{detail}".rstrip("："))
    return "\n".join(lines) or "（无步骤信息）"


def _build_user_prompt(payload: ScriptRequest) -> str:
    params = json.dumps(payload.params, ensure_ascii=False, default=str, indent=2)
    metrics = json.dumps(payload.metrics, ensure_ascii=False, default=str, indent=2)
    parts = [
        f"章节：{payload.chapter_title or '未提供'}",
        f"案例：{payload.case_name or payload.case_id or '未提供'}",
        f"可调参数：\n{params}",
        f"运行指标：\n{metrics}",
        f"算法步骤：\n{_format_steps(payload.steps)}",
    ]
    if payload.offline_draft.strip():
        parts.append(f"离线规则草稿（仅供参考，可改写并润色，需保留其中的关键数字）：\n{payload.offline_draft}")
    return "\n\n".join(parts)


def _offline(payload: ScriptRequest, reason: str) -> ApiResponse[ScriptResponse]:
    return ok(
        ScriptResponse(
            script=payload.offline_draft,
            source="offline",
            model=LLM_MODEL if llm.is_configured() else "",
            message=reason,
        )
    )


@router.get("/status", response_model=ApiResponse[dict])
def assistant_status():
    return ok({"configured": llm.is_configured(), "model": LLM_MODEL})


@router.post("/script", response_model=ApiResponse[ScriptResponse])
async def generate_script(payload: ScriptRequest):
    if not llm.is_configured():
        return _offline(payload, "未配置在线大模型，已回退离线规则讲解稿")

    try:
        text = await llm.generate(SYSTEM_PROMPT, _build_user_prompt(payload))
    except llm.LLMUnavailableError as exc:
        logger.warning("讲解稿在线生成失败，回退离线：%s", exc.message)
        return _offline(payload, f"{exc.message}；已回退离线规则讲解稿")

    return ok(ScriptResponse(script=text, source="llm", model=LLM_MODEL, message="由在线大模型生成"))
