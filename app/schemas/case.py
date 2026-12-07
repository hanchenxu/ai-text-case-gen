"""测试用例数据结构（）

用 Pydantic v2 强约束输出——这是 LLM 结构化输出的契约，也是后续评测的基础。
"""

from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class Priority(str, Enum):
    """优先级枚举。分级定义待用户（测试专家）确认。"""

    P0 = "P0"  # 核心流程 / 阻塞级
    P1 = "P1"  # 重要功能 / 历史缺陷相关
    P2 = "P2"  # 一般功能 / 边界场景
    P3 = "P3"  # UI / 文案等低影响


class TestCase(BaseModel):
    case_id: str = Field(..., description="用例唯一标识，如 TC-001")
    title: str = Field(..., description="用例标题，一句话说清验证点")
    preconditions: List[str] = Field(default_factory=list, description="前置条件列表")
    steps: List[str] = Field(..., min_length=1, description="执行步骤，按顺序")
    expected_results: List[str] = Field(..., min_length=1, description="预期结果列表")
    priority: Priority = Field(..., description="用例优先级")
    requirement_ref: str = Field(..., description="关联的需求点 / 需求编号")


class TestSuite(BaseModel):
    requirement: str = Field(..., description="本用例集对应的需求文本或摘要")
    cases: List[TestCase] = Field(..., min_length=1, description="用例列表")


if __name__ == "__main__":
    # 打印 JSON Schema——用它约束 LLM 结构化输出
    import json

    print(json.dumps(TestSuite.model_json_schema(), ensure_ascii=False, indent=2))
