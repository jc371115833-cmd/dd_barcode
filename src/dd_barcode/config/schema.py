from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

class BaseConfig(BaseModel):   # 基础配置类
    model_config = ConfigDict(extra="forbid")   # 禁止额外字段
    
class TaskConfig(BaseConfig):
    mode: Literal["detect_only", "decode_only", "detect_decode"] = "detect_decode"  # 只允许这三个值
    source: str = "test.jpg"
    camera_config_path: str = "camera.yaml"

class DetectorPreprocessConfig(BaseConfig):

    grayscale: Optional[bool] = False
    enhance_contrast: Optional[bool] = False
    clahe_clip_limit: Optional[float] = 2.0
    clahe_tile_grid_size: Optional[int] = 8
    denoise: Optional[str] = "none"
    gaussian_kernel_size: Optional[int] = 3
    median_kernel_size: Optional[int] = 3
    binarize: Optional[str] = "none"
    adaptive_block_size: Optional[int] = 31
    adaptive_c: Optional[int] = 5
    morphology: Optional[str] = "none"
    morphology_kernel_size: Optional[int] = 3
    deskew: Optional[bool] = False

class DetectorConfig(BaseConfig):

    name: str = "yolo"
    params: Dict[str, Any] = Field(default_factory=dict)

class PipelineConfig(BaseConfig):

    use_class_prior: bool = False
    prior_min_conf: float = 0.0
    class_symbol_map: Dict[str, List[str]] = Field(default_factory=dict)

class DecoderPreprocessConfig(BaseConfig):

    enabled: bool = False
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


class DecoderConfig(BaseConfig):

    name: str = "zxing"
    params: Dict[str, Any] = Field(default_factory=dict)


class OutputConfig(BaseConfig):

    verbose: bool = True
    save: bool = False
    save_dir: Optional[str] = None
    show: bool = False
    save_csv: bool = True
    save_summary: bool = True
    save_preprocess_steps: bool = False


class CameraConfig(BaseConfig):

    camera_index: int = 0
    target_fps: Optional[float] = 30.0
    max_frames: Optional[int] = None
    
    show_window: bool = True
    window_title: str = "YOLOZXing Modular Camera"
    quit_key: str = "q"
    show_overlay: bool = True
    show_fps: bool = True
    show_mode: bool = True
    show_frame_index: bool = True
    
    save_video: bool = True
    video_name: Optional[str] = None
    video_codec: str = "mp4v"
    video_fps: Optional[float] = None
    save_frames: bool = False
    
class AppConfig(BaseConfig):

    task: TaskConfig = Field(default_factory=TaskConfig)
    preprocess_detector: DetectorPreprocessConfig = Field(default_factory=DetectorPreprocessConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    preprocess_decoder: DecoderPreprocessConfig = Field(default_factory=DecoderPreprocessConfig)
    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)