"""对外返回结果的数据封装。

这两个类是高层 API 的“手感层”：

- `ScanResult` 表示单张图的检测/解码结果
- `ScanResults` 表示多张图或视频帧的结果集合
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from .core.entities import DecodeResult, Detection


@dataclass
class ScanResult:
    """单张图像的扫描结果。"""

    decodes: List[DecodeResult] = field(default_factory=list)
    detections: List[Detection] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    image_path: Optional[str] = None

    @property
    def codes(self) -> List[str]:
        """仅返回解码文本，便于快速拿结果。"""
        return [d.text for d in self.decodes]

    @property
    def types(self) -> List[str]:
        """仅返回码制类型，顺序与 `codes` 保持一致。"""
        return [d.code_type for d in self.decodes]

    def __iter__(self) -> Iterator[DecodeResult]:
        """允许直接 `for code in result` 遍历解码项。"""
        return iter(self.decodes)

    def __len__(self) -> int:
        """返回解码成功的条码数量。"""
        return len(self.decodes)

    def __bool__(self) -> bool:
        """有检测框或解码结果时为 True，兼容 `detect_only` 模式。"""
        return bool(self.decodes or self.detections)

    def __getitem__(self, index: int) -> DecodeResult:
        return self.decodes[index]

    def __repr__(self) -> str:
        return f"ScanResult(codes={len(self.decodes)}, dets={len(self.detections)}, path={self.image_path!r})"


@dataclass
class ScanResults:
    """多张图像或多帧视频的结果集合。"""

    results: List[ScanResult] = field(default_factory=list)
    history_limit: Optional[int] = None
    _total_images: int = 0
    _total_codes: int = 0
    _total_detections: int = 0

    @property
    def all_codes(self) -> List[str]:
        """汇总所有图片/帧中的解码文本。"""
        return [c for r in self.results for c in r.codes]

    @property
    def total_codes(self) -> int:
        """统计总共解码到多少个条码。"""
        if self._total_images > 0:
            return self._total_codes
        return sum(len(r) for r in self.results)

    @property
    def total_detections(self) -> int:
        """统计总共检测到多少个候选框。"""
        if self._total_images > 0:
            return self._total_detections
        return sum(len(r.detections) for r in self.results)

    @property
    def total_images(self) -> int:
        """统计总共处理过多少张图片/帧。"""
        if self._total_images > 0:
            return self._total_images
        return len(self.results)

    def append(self, result: ScanResult) -> None:
        """追加一条结果，并维护累计统计与历史上限。"""

        self._total_images += 1
        self._total_codes += len(result)
        self._total_detections += len(result.detections)

        if self.history_limit == 0:
            return

        self.results.append(result)
        if self.history_limit is not None and self.history_limit > 0:
            overflow = len(self.results) - self.history_limit
            if overflow > 0:
                del self.results[:overflow]

    def __iter__(self) -> Iterator[ScanResult]:
        """允许直接 `for img_result in results` 遍历每张图结果。"""
        return iter(self.results)

    def __len__(self) -> int:
        return self.total_images

    def __bool__(self) -> bool:
        return bool(self.total_codes or self.total_detections or self.results)

    def __getitem__(self, index: int) -> ScanResult:
        return self.results[index]

    def summary(self) -> Dict[str, Any]:
        """返回适合打印、日志记录或转 JSON 的简要统计信息。"""
        return {
            "images": self.total_images,
            "total_codes": self.total_codes,
            "total_detections": self.total_detections,
            "stored_history": len(self.results),
            "history_limit": self.history_limit,
            "per_image": [
                {
                    "path": r.image_path,
                    "codes": len(r),
                    "detections": len(r.detections),
                }
                for r in self.results
            ],
        }

    def __repr__(self) -> str:
        return f"ScanResults(images={self.total_images}, codes={self.total_codes})"
