"""
config 包
================================================================================
负责管理系统中所有 YAML 配置文件解析和强类型映射。

功能概述:
    - schema.py 定义了所有配置的数据结构 (AppConfig, DetectorConfig, DecoderConfig 等)
    - loader.py 负责相对路径转绝对路径、配置项加载等业务逻辑
        - load_config() / load_camera_config() 负责读取 YAML 并转换为强类型的 Pydantic 配置实体

对外接口:
    - AppConfig: 主应用程序的配置数据模型
    - CameraConfig: 摄像头与视频流的配置数据模型
    - load_config(path: str): 读取主配置 (config.yaml) 并解析为 AppConfig 实体
    - load_camera_config(path: str): 读取摄像头配置 (camera_config.yaml) 并解析为 CameraConfig 实体
================================================================================
"""

from .loader import load_camera_config, load_config
from .schema import AppConfig, CameraConfig

__all__ = [
    "AppConfig",
    "CameraConfig",
    "load_camera_config",
    "load_config",
]
