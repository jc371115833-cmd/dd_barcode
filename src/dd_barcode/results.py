from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from .core.entities import DecodeResult, Detection


@dataclass
class ScanResult:
    decodes: List[DecodeResult] = field(default_factory=list)
    detections: List[Detection] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    image_path: Optional[str] = None

    @property
    def codes(self) -> List[str]:
        return [d.text for d in self.decodes]

    @property
    def types(self) -> List[str]:
        return [d.code_type for d in self.decodes]

    def __iter__(self) -> Iterator[DecodeResult]:
        return iter(self.decodes)

    def __len__(self) -> int:
        return len(self.decodes)

    def __bool__(self) -> bool:
        return len(self.decodes) > 0

    def __getitem__(self, index: int) -> DecodeResult:
        return self.decodes[index]

    def __repr__(self) -> str:
        return f"ScanResult(codes={len(self.decodes)}, dets={len(self.detections)}, path={self.image_path!r})"


@dataclass
class ScanResults:
    results: List[ScanResult] = field(default_factory=list)

    @property
    def all_codes(self) -> List[str]:
        return [c for r in self.results for c in r.codes]

    @property
    def total_codes(self) -> int:
        return sum(len(r) for r in self.results)

    @property
    def total_detections(self) -> int:
        return sum(len(r.detections) for r in self.results)

    def __iter__(self) -> Iterator[ScanResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __bool__(self) -> bool:
        return self.total_codes > 0

    def __getitem__(self, index: int) -> ScanResult:
        return self.results[index]

    def summary(self) -> Dict[str, Any]:
        return {
            "images": len(self.results),
            "total_codes": self.total_codes,
            "total_detections": self.total_detections,
            "per_image": [{"path": r.image_path, "codes": len(r)} for r in self.results],
        }

    def __repr__(self) -> str:
        return f"ScanResults(images={len(self.results)}, codes={self.total_codes})"
