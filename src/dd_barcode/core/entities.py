
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    bbox: BBox
    score: float = 0.0
    class_id: Optional[int] = None
    class_name: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecodeResult:
    text: str
    code_type: str
    bbox: Optional[BBox] = None
    score: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutput:
    detections: List[Detection] = field(default_factory=list)
    decodes: List[DecodeResult] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
