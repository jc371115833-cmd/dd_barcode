"""
config 包
================================================================================
负责管理系统中所有 YAML 配置文件解析和强类型映射。

功能概述:
    - load_config() / load_camera_config() 负责读取 YAML 并转换为强类型的 Dataclass 配置实体
    - schema.py 定义了所有配置的数据结构 (AppConfig, DetectorConfig, DecoderConfig 等)
    - loader.py 负责相对路径转绝对路径、mode 合法性校验等业务逻辑

对外接口:
    load_config(path: str) -> AppConfig
        读取 config.yaml 并映射为 AppConfig 实体

    load_camera_config(path: str) -> CameraConfig
        读取 camera_config.yaml 并映射为 CameraConfig 实体

内部模块:
    schema.py   -> 配置数据类定义
    loader.py   -> 配置加载与解析逻辑
================================================================================
"""
