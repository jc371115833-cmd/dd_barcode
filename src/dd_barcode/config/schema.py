from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CameraSwitchConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool = False
    config_path: str = "camera_config.yaml"


class InputConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: str


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verbose: bool = True


class DetectorPreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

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


class DecoderPreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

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


class DetectorConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "yolo"
    params: Dict[str, Any] = Field(default_factory=dict)


class DecoderConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = "zxing"
    params: Dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    use_class_prior: bool = False
    prior_min_conf: float = 0.0
    class_symbol_map: Dict[str, List[str]] = Field(default_factory=dict)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    save: bool = False
    save_dir: Optional[str] = None
    show: bool = False
    save_csv: bool = True
    save_summary: bool = True
    save_preprocess_steps: bool = False


class CameraDisplayConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    show_window: bool = True
    window_title: str = "YOLOZXing Modular Camera"
    quit_key: str = "q"
    show_overlay: bool = True
    show_fps: bool = True
    show_mode: bool = True
    show_frame_index: bool = True


class CameraOutputConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    save_video: bool = True
    video_name: Optional[str] = None
    video_codec: str = "mp4v"
    video_fps: Optional[float] = None
    save_frames: bool = False


class CameraConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    camera_index: int = 0
    target_fps: Optional[float] = 30.0
    max_frames: Optional[int] = None
    display: CameraDisplayConfig = Field(default_factory=CameraDisplayConfig)
    output: CameraOutputConfig = Field(default_factory=CameraOutputConfig)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["detect_only", "decode_only", "detect_decode"] = "detect_decode"
    camera: CameraSwitchConfig = Field(default_factory=CameraSwitchConfig)
    input: InputConfig = Field(default_factory=lambda: InputConfig(source="test.jpg"))
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    preprocess_detector: DetectorPreprocessConfig = Field(default_factory=DetectorPreprocessConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    preprocess_decoder: DecoderPreprocessConfig = Field(default_factory=DecoderPreprocessConfig)
    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @field_validator("mode", mode="before")
    @classmethod
    def _validate_mode(cls, v: Any) -> str:
        valid_modes = {"detect_only", "decode_only", "detect_decode"}
        if v not in valid_modes:
            raise ValueError(f"mode 必须是以下值之一: {valid_modes}，实际值: {v}")
        return v
