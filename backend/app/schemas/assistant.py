"""学习助手接口数据模型。"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AssistantStep(BaseModel):
    title: Optional[str] = None
    description: Optional[str] = None
    formula: Optional[str] = None


class AssistantControl(BaseModel):
    handle: str
    type: str = "slider"
    value: Any = None
    label: str = ""
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    options: List[Dict[str, str]] = Field(default_factory=list)


class NavCandidate(BaseModel):
    path: str
    label: str


class UiAction(BaseModel):
    """页面注册的可代执行动作（导出、运行、打开报告等）。"""

    handle: str
    label: str = ""
    kind: str = "custom"


class AssistantContext(BaseModel):
    chapter_id: str = ""
    chapter_title: str = ""
    case_id: str = ""
    case_name: str = ""
    page_title: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    steps: List[AssistantStep] = Field(default_factory=list)
    controls: Dict[str, AssistantControl] = Field(default_factory=dict)
    nav_candidates: List[NavCandidate] = Field(default_factory=list)
    images: int = 0
    charts: int = 0
    # 页面可见内容摘要（标题/按钮/图像说明/表格），供页面答疑与操作指导。
    page_content: str = ""
    # 可代执行动作清单；CLICK 控制符只能使用其中的 handle。
    ui_actions: List[UiAction] = Field(default_factory=list)
    # 图表数据表、指标与统计摘要，供数据分析；结构由前端 dataDigest 生成。
    data_digest: Dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = ""
    action: str = "free_chat"
    context: AssistantContext = Field(default_factory=AssistantContext)
    history: List[ChatMessage] = Field(default_factory=list)
    image: Optional[str] = None
    offline_answer: str = ""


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
