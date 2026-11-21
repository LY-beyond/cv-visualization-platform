"""学习助手接口：流式对话、控制符协议与讲解稿生成。

模型不可用时自动回退前端提交的离线答案/草稿，保证课堂演示不中断。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.core import llm
from app.core.config import LLM_MODEL, LLM_VISION_MODEL
from app.core.response import ApiResponse, ok
from app.schemas.assistant import (
    AssistantContext,
    ChatRequest,
    ScriptRequest,
    ScriptResponse,
)

router = APIRouter(prefix="/assistant", tags=["学习助手"])
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是「计算机视觉交互式教学平台」的学习助手，服务对象是本科生与授课教师。
平台按章节组织内容：图像基础、特征与匹配、图像分类、图像分割、目标检测、人脸识别、图像拼接、立体视觉、多模态等。
请结合【页面上下文】回答问题：解释算法原理、分析参数影响、诊断运行结果、生成课堂讲解稿或实验报告说明。
回答使用中文，简洁专业，适当使用小标题、列表与公式。不要编造上下文里没有的数字或结论。

【页面主动控制权】
context.controls 列出了页面当前可操作的控件，每项包含 handle、type、value、min/max/step、label。
需要改参数或引导用户观察时，把控制符单独放在一行，句柄必须一字不差地照抄：
- [SET_PARAM: handle | 值]                    一次性把参数改为目标值
- [SWEEP_PARAM: handle | 起始值 | 终止值 | 秒数]  在区间内连续调节（1~20 秒，默认 6 秒）
- [HIGHLIGHT: handle]                         滚动到并高亮该控件
- [NAVIGATE: 路径]                            只能从 nav_candidates 的 path 中选择
当用户说“动态观察 / 逐步 / 从 A 调到 B”时，优先用 SWEEP_PARAM，而不是逐条 SET_PARAM。

【绝对要求】
1. 不要向用户暴露 handle、控件清单或控制符本身；控制符必须独占一行，不加序号、括号或代码块。
2. 系统会静默执行控制符，正文必须用自然语言说明结果，例如“我已把阈值从 50 调到 120”。
3. NAVIGATE 只能使用 nav_candidates 里的路径，禁止编造。
4. 即使用户只要求跳转，也要先写一句确认文字，禁止整条回复只有控制符。
5. SWEEP_PARAM 只用于数值型控件，一次回答最多 2 条，起止值不能相等，并说明耗时。
6. 用户没有提供截图时不要假装看到了画面；有截图时可结合画面描述现象。"""

ACTION_HINTS = {
    "explain_algorithm": "请用三到五段讲清当前页面的算法：解决什么问题、核心步骤、关键公式、输入输出。",
    "analyze_params": "请分析当前参数的含义与取值影响，指出推荐范围和常见误区。",
    "diagnose_result": "请结合当前参数与指标诊断结果，指出异常、原因和下一步调参建议。",
    "video_script": "请生成一段 40~80 秒的课堂演示讲解稿，口语化、可直接照读。",
    "report_text": "请生成实验报告中的功能说明段落：目的、方法、参数设置、结果与结论。",
}


def _format_steps(context: AssistantContext) -> str:
    lines = []
    for index, step in enumerate(context.steps, start=1):
        detail = step.description or ""
        lines.append(f"{index}. {step.title or '步骤'}：{detail}".rstrip("："))
    return "\n".join(lines) or "（无）"


def _context_text(context: AssistantContext) -> str:
    params = json.dumps(context.params, ensure_ascii=False, default=str)
    metrics = json.dumps(context.metrics, ensure_ascii=False, default=str)
    controls = json.dumps(
        {name: control.model_dump(exclude_none=True) for name, control in context.controls.items()},
        ensure_ascii=False,
        default=str,
    )
    nav = json.dumps([item.model_dump() for item in context.nav_candidates], ensure_ascii=False)
    return "\n".join([
        f"章节: {context.chapter_title or context.chapter_id or '未提供'}",
        f"案例: {context.case_name or context.case_id or '未提供'}",
        f"页面标题: {context.page_title or '未提供'}",
        f"参数(params): {params}",
        f"指标(metrics): {metrics}",
        f"算法步骤:\n{_format_steps(context)}",
        f"可操作控件(controls): {controls}",
        f"允许跳转候选(nav_candidates): {nav}",
        f"结果规模: {context.images} 张图像 / {context.charts} 个图表",
    ])


def _build_messages(payload: ChatRequest, use_image: bool) -> List[Dict[str, Any]]:
    question = (payload.question or ACTION_HINTS.get(payload.action, "")).strip()
    text = f"【页面上下文】\n{_context_text(payload.context)}\n\n【用户问题】\n{question}"
    if use_image:
        user_content: Any = [
            {"type": "text", "text": text + "\n\n（附：当前页面截图，请结合画面回答）"},
            {"type": "image_url", "image_url": {"url": payload.image}},
        ]
    else:
        user_content = text

    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in payload.history[-6:]:
        if item.role in ("user", "assistant") and item.content:
            messages.append({"role": item.role, "content": item.content})
    messages.append({"role": "user", "content": user_content})
    return messages


def _sse(data: Dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/status", response_model=ApiResponse[dict])
def assistant_status():
    return ok({
        "configured": llm.is_configured(),
        "model": LLM_MODEL,
        "vision": {
            "configured": llm.vision_configured(),
            "model": LLM_VISION_MODEL,
        },
    })


@router.post("/chat")
async def assistant_chat(payload: ChatRequest):
    if not llm.is_configured():
        return _offline_stream(payload, "未配置在线大模型，已回退离线答案")

    use_image = bool(payload.image and llm.vision_configured())
    endpoint = llm.vision_endpoint() if use_image else llm.text_endpoint()
    if endpoint is None:
        use_image = False
        endpoint = llm.text_endpoint()
    messages = _build_messages(payload, use_image)

    async def generate():
        emitted = False
        try:
            async for chunk in llm.stream_chat(endpoint, messages):
                emitted = True
                yield _sse({"content": chunk})
        except llm.LLMUnavailableError as exc:
            logger.warning("助手流式生成失败：%s", exc.message)
            if not emitted:
                fallback = payload.offline_answer or f"⚠ {exc.message}"
                yield _sse({"content": fallback})
                yield _sse({"done": True, "source": "offline", "message": exc.message})
                return
            yield _sse({"error": exc.message})
        yield _sse({"done": True, "source": "llm"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _offline_stream(payload: ChatRequest, reason: str) -> StreamingResponse:
    async def generate():
        yield _sse({"content": payload.offline_answer or f"⚠ {reason}"})
        yield _sse({"done": True, "source": "offline", "message": reason})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/script", response_model=ApiResponse[ScriptResponse])
async def generate_script(payload: ScriptRequest):
    if not llm.is_configured():
        return ok(ScriptResponse(script=payload.offline_draft, source="offline",
                                 message="未配置在线大模型，已回退离线规则讲解稿"))
    user_prompt = _script_prompt(payload)
    try:
        text = await llm.complete(llm.text_endpoint(), [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
    except llm.LLMUnavailableError as exc:
        logger.warning("讲解稿在线生成失败，回退离线：%s", exc.message)
        return ok(ScriptResponse(script=payload.offline_draft, source="offline",
                                 model=LLM_MODEL, message=f"{exc.message}；已回退离线规则讲解稿"))
    return ok(ScriptResponse(script=text, source="llm", model=LLM_MODEL, message="由在线大模型生成"))


def _script_prompt(payload: ScriptRequest) -> str:
    steps = "\n".join(
        f"{index}. {step.title or '步骤'}：{step.description or ''}".rstrip("：")
        for index, step in enumerate(payload.steps, start=1)
    ) or "（无步骤信息）"
    parts = [
        f"章节：{payload.chapter_title or '未提供'}",
        f"案例：{payload.case_name or payload.case_id or '未提供'}",
        f"可调参数：\n{json.dumps(payload.params, ensure_ascii=False, default=str, indent=2)}",
        f"运行指标：\n{json.dumps(payload.metrics, ensure_ascii=False, default=str, indent=2)}",
        f"算法步骤：\n{steps}",
    ]
    if payload.offline_draft.strip():
        parts.append(f"离线规则草稿（可改写润色，需保留关键数字）：\n{payload.offline_draft}")
    return "\n\n".join(parts)
