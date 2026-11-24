"""交互案例接口：列表、详情与执行。"""

import base64
import binascii
from typing import List, Optional

from fastapi import APIRouter, Query

from app.cases.base import DecodedCaseInputs
from app.cases.registry import case_registry
from app.core.exceptions import AppError, NotImplementedFeatureError
from app.core.response import ApiResponse, ok
from app.schemas.case import CaseMeta, CaseRequest
from app.schemas.common import CaseOutput

router = APIRouter(prefix="/cases", tags=["案例"])


@router.get("", response_model=ApiResponse[List[CaseMeta]])
def list_cases(chapter: Optional[str] = Query(default=None)):
    items = case_registry.list_meta()
    if chapter:
        items = [item for item in items if item.chapter == chapter]
    return ok(items)


@router.get("/{case_id}", response_model=ApiResponse[CaseMeta])
def get_case(case_id: str):
    return ok(case_registry.get(case_id).meta)


def _decode_base64_image(value: Optional[str], label: str) -> Optional[bytes]:
    if not value:
        return None
    encoded = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AppError(f"{label}不是有效的 base64 图像") from exc
    if not decoded:
        raise AppError(f"{label}内容为空")
    return decoded


@router.post("/{case_id}/execute", response_model=ApiResponse[CaseOutput])
def execute_case(case_id: str, payload: CaseRequest):
    case = case_registry.get(case_id)
    if not case.meta.implemented:
        raise NotImplementedFeatureError(f"案例「{case.meta.name}」尚未接入后端计算")

    image_bytes = _decode_base64_image(payload.image, "image")
    inputs = DecodedCaseInputs(
        left=_decode_base64_image(payload.inputs.left if payload.inputs else None, "左图"),
        right=_decode_base64_image(payload.inputs.right if payload.inputs else None, "右图"),
        mask=_decode_base64_image(payload.inputs.mask if payload.inputs else None, "种子掩码"),
    )
    provided = inputs.provided()
    unsupported = set(provided) - set(case.supported_inputs)
    if unsupported:
        names = "、".join(sorted(unsupported))
        raise AppError(f"案例「{case.meta.name}」不支持扩展输入：{names}")

    try:
        if provided:
            result = case.execute_extended(payload.params, image_bytes, inputs)
        else:
            result = case.execute(payload.params, image_bytes)
    except NotImplementedError as exc:
        raise NotImplementedFeatureError(str(exc)) from exc
    except ValueError as exc:
        raise AppError(str(exc)) from exc
    return ok(result)
