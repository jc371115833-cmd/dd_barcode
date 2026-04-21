
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class InputConfig:
    source: str


@dataclass
class RuntimeConfig:
    verbose: bool = True


@dataclass
class DetectorPreprocessConfig:
    grayscale: bool = False
    enhance_contrast: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    denoise: str = "none"
    gaussian_kernel_size: int = 3
    median_kernel_size: int = 3
    binarize: str = "none"
    adaptive_block_size: int = 31
    adaptive_c: int = 5
    morphology: str = "none"
    morphology_kernel_size: int = 3
    deskew: bool = False


@dataclass
class DecoderPreprocessConfig:
    enabled: bool = True
    grayscale: Optional[bool] = None
    enhance_contrast: Optional[bool] = None
    clahe_clip_limit: Optional[float] = None
    clahe_tile_grid_size: Optional[int] = None
    denoise: Optional[str] = None
    gaussian_kernel_size: Optional[int] = None
    median_kernel_size: Optional[int] = None
    binarize: Optional[str] = None
    adaptive_block_size: Optional[int] = None
    adaptive_c: Optional[int] = None
    morphology: Optional[str] = None
    morphology_kernel_size: Optional[int] = None
    deskew: Optional[bool] = None


@dataclass
class DetectorConfig:
    name: str = "yolo"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecoderConfig:
    name: str = "zxing"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineConfig:
    use_class_prior: bool = False
    prior_min_conf: float = 0.0
    class_symbol_map: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class OutputConfig:
    save: bool = False
    save_dir: Optional[str] = None
    show: bool = False
    save_csv: bool = True
    save_summary: bool = True


@dataclass
class AppConfig:
    mode: str = "detect_decode"
    input: InputConfig = field(default_factory=lambda: InputConfig(source="test.jpg"))
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    preprocess_detector: DetectorPreprocessConfig = field(default_factory=DetectorPreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    preprocess_decoder: DecoderPreprocessConfig = field(default_factory=DecoderPreprocessConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
