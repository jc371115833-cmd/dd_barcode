"""Pydantic 配置模型定义。"""

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class BaseConfig(BaseModel):
    """所有配置模型的公共基类。

    功能描述:
        - 统一启用严格字段校验
        - 禁止配置文件中出现未声明字段，避免拼写错误被静默忽略
    """

    model_config = ConfigDict(extra="forbid")


class TaskConfig(BaseConfig):
    """任务级配置。

    功能描述:
        控制本次运行的模式、输入源和摄像头配置文件位置。
    """

    mode: Literal["detect_only", "decode_only", "detect_decode"] = "detect_decode"
    source: str = "test.jpg"
    camera_config_path: str = "camera.yaml"
    image_prefetch_queue_size: int = 2
    camera_prefetch_queue_size: int = 1


class DetectorConfig(BaseConfig):
    """检测器配置。"""

    name: str = "yolo"
    params: Dict[str, Any] = Field(default_factory=dict)


class DecoderRouteConfig(BaseConfig):
    """单个类别对应的解码路由配置。"""

    primary: str
    fallbacks: List[str] = Field(default_factory=list)


class DecoderRouterConfig(BaseConfig):
    """分类解码路由配置。"""

    enabled: bool = False
    default_decoder: Optional[str] = None
    routes: Dict[str, DecoderRouteConfig] = Field(default_factory=dict)


class PipelineConfig(BaseConfig):
    """检测与解码之间的组合策略配置。"""

    use_class_prior: bool = False
    full_image_fallback: bool = False
    prior_min_conf: float = 0.0
    class_symbol_map: Dict[str, List[str]] = Field(default_factory=dict)
    decoder_router: DecoderRouterConfig = Field(default_factory=DecoderRouterConfig)


class DecoderPreprocessConfig(BaseConfig):
    """解码前预处理配置。"""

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
    """解码器配置。"""

    name: str = "zxing"
    params: Dict[str, Any] = Field(default_factory=dict)


class OutputConfig(BaseConfig):
    """输出控制配置。"""

    verbose: bool = True
    save: bool = False
    save_dir: Optional[str] = None
    show: bool = False
    save_visualization: bool = True
    save_csv: bool = True
    save_summary: bool = True
    save_preprocess_steps: bool = False
    evaluate_yolo: bool = False


class CameraConfig(BaseConfig):
    """摄像头模式配置。"""

    camera_index: Union[int, str] = 0
    target_fps: Optional[float] = 30.0
    max_frames: Optional[int] = None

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
    """应用主配置。"""

    task: TaskConfig = Field(default_factory=TaskConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    preprocess_decoder: DecoderPreprocessConfig = Field(
        default_factory=DecoderPreprocessConfig
    )
    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
