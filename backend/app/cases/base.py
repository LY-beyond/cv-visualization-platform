"""统一案例契约：元信息 + 参数 + 执行并返回结构化可视化结果。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

from app.schemas.case import CaseInputName, CaseMeta
from app.schemas.common import CaseOutput


@dataclass(frozen=True)
class DecodedCaseInputs:
    """路由已解码、案例尚待按语义校验的二进制扩展输入。"""

    left: Optional[bytes] = None
    right: Optional[bytes] = None
    mask: Optional[bytes] = None

    def provided(self) -> Tuple[CaseInputName, ...]:
        return tuple(name for name in ("left", "right", "mask") if getattr(self, name))


class BaseCase(ABC):
    supported_inputs: ClassVar[Tuple[CaseInputName, ...]] = ()

    def __init__(self, meta: CaseMeta) -> None:
        self.meta = meta

    @abstractmethod
    def execute(self, params: Dict[str, Any], image: Any = None) -> CaseOutput:
        """执行案例计算，返回图像、叠加标注、图表与中间步骤。"""
        raise NotImplementedError

    def execute_extended(
        self,
        params: Dict[str, Any],
        image: Any = None,
        inputs: Optional[DecodedCaseInputs] = None,
    ) -> CaseOutput:
        """扩展输入默认委托旧接口；未声明扩展能力的案例明确拒绝输入。"""
        if inputs and inputs.provided():
            raise NotImplementedError(f"案例「{self.meta.name}」不支持扩展输入")
        return self.execute(params, image)
