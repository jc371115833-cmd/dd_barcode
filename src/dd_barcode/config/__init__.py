"""配置模型与 YAML 加载器导出。"""

from .loader import load_camera_config, load_config
from .schema import AppConfig, CameraConfig

__all__ = [
    "AppConfig",
    "CameraConfig",
    "load_camera_config",
    "load_config",
]
