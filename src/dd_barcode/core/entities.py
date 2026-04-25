"""核心数据实体定义。"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# 边界框统一使用 `(x, y, w, h)`，即左上角坐标加宽高。
BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    """检测阶段输出的结构化结果。"""

    bbox: BBox
    score: float = 0.0
    class_id: Optional[int] = None
    class_name: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecodeResult:
    """解码阶段输出的结构化结果。"""

    text: str
    code_type: str
    bbox: Optional[BBox] = None
    score: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutput:
    """单张图像处理后的统一返回对象。"""

    detections: List[Detection] = field(default_factory=list)
    decodes: List[DecodeResult] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
