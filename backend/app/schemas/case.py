"""交互案例元信息与执行请求。"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.common import ParamSpec

CaseInputName = Literal["left", "right", "mask"]


class CaseInputs(BaseModel):
    """可选扩展输入；值为不带 data URL 前缀的 base64 图像。"""

    left: Optional[str] = Field(default=None, description="左图或基准图")
    right: Optional[str] = Field(default=None, description="右图或待配准图")
    mask: Optional[str] = Field(default=None, description="单通道种子掩码：0=未知，1=前景，2=背景")


class CaseMeta(BaseModel):
    id: str
    name: str
    chapter: str
    description: str
    implementation: Literal["backend", "frontend", "hybrid"] = "backend"
    params: List[ParamSpec] = Field(default_factory=list)
    implemented: bool = False
    supported_inputs: List[CaseInputName] = Field(default_factory=list)


class CaseRequest(BaseModel):
    params: Dict[str, Any] = Field(default_factory=dict)
    image: Optional[str] = Field(default=None, description="base64 编码图片；为空则使用内置示例")
    inputs: Optional[CaseInputs] = Field(default=None, description="声明支持后方可使用的左右图与种子掩码")
    dataset_id: Optional[str] = None
    sample_index: Optional[int] = None
