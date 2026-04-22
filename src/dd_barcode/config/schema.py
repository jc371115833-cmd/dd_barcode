
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CameraSwitchConfig:
    enabled: bool = False
    config_path: str = "camera_config.yaml"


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
    save_preprocess_steps: bool = False


@dataclass
class CameraDisplayConfig:
    show_window: bool = True
    window_title: str = "YOLOZXing Modular Camera"
    quit_key: str = "q"
    show_overlay: bool = True
    show_fps: bool = True
    show_mode: bool = True
    show_frame_index: bool = True


@dataclass
class CameraOutputConfig:
    save_video: bool = True
    video_name: Optional[str] = None
    video_codec: str = "mp4v"
    video_fps: Optional[float] = None
    save_frames: bool = False


@dataclass
class CameraConfig:
    camera_index: int = 0
    target_fps: Optional[float] = 30.0
    max_frames: Optional[int] = None
    display: CameraDisplayConfig = field(default_factory=CameraDisplayConfig)
    output: CameraOutputConfig = field(default_factory=CameraOutputConfig)


@dataclass
class AppConfig:
    mode: str = "detect_decode"
    camera: CameraSwitchConfig = field(default_factory=CameraSwitchConfig)
    input: InputConfig = field(default_factory=lambda: InputConfig(source="test.jpg"))
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    preprocess_detector: DetectorPreprocessConfig = field(default_factory=DetectorPreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    preprocess_decoder: DecoderPreprocessConfig = field(default_factory=DecoderPreprocessConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
