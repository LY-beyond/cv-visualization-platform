"""学习助手接口数据模型。"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AssistantStep(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    formula: Optional[str] = None


class ScriptRequest(BaseModel):
    chapter_title: str = ""
    case_id: str = ""
    case_name: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    steps: List[AssistantStep] = Field(default_factory=list)
    offline_draft: str = ""


class ScriptResponse(BaseModel):
    script: str
    source: str  # llm | offline
    model: str = ""
    message: str = ""
