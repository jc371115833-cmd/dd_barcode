from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# 定义了一个 BBox（Bounding Box 边界框）的类型。
# 它是一个包含 4 个整数的元组，分别代表：(左上角X坐标, 左上角Y坐标, 宽度, 高度)
BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    """
    【检测结果】的数据结构
    当 YOLO 模型在图片中找到了一个条码，就会生成一个 Detection 对象。
    """
    # 条码在图片中的位置框 (x, y, w, h)
    bbox: BBox
    # AI 认为它是条码的自信程度 (0.0 到 1.0 之间)
    score: float = 0.0
    # 类别ID（比如 0 代表二维码，1 代表一维码）
    class_id: Optional[int] = None
    # 类别名称（比如 "QR_CODE", "CODE_128"）
    class_name: Optional[str] = None
    # 附加信息（用来存放一些额外的数据字典，默认是一个空字典）
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecodeResult:
    """
    【解码结果】的数据结构
    当 ZXing 从条码图片中成功读出了文字，就会生成一个 DecodeResult 对象。
    """
    # 解码出来的文本内容，比如 "https://www.example.com" 或者 "123456789"
    text: str
    # 码的类型，比如 "QR_CODE"
    code_type: str
    # 码的位置框（有些解码器也能顺便给出位置，如果没有就是 None）
    bbox: Optional[BBox] = None
    # 解码的质量/置信度
    score: Optional[float] = None
    # 附加信息
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOutput:
    """
    【最终输出】的数据结构
    整个程序跑完一张图片后，会把所有的结果打包进这个对象里返回给用户。
    """
    # 图片里所有被检测出来的条码列表
    detections: List[Detection] = field(default_factory=list)
    # 所有成功读出文字的解码结果列表
    decodes: List[DecodeResult] = field(default_factory=list)
    # 统计信息（比如预处理花了多少毫秒，检测花了多少毫秒，用来做性能分析）
    stats: Dict[str, float] = field(default_factory=dict)
