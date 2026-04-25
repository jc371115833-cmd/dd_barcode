"""YAML 配置加载器。"""

from pathlib import Path
from typing import Any, Dict

import yaml

from .schema import (
    AppConfig,
    CameraConfig,
    DecoderConfig,
    DecoderPreprocessConfig,
    DetectorConfig,
    OutputConfig,
    PipelineConfig,
    TaskConfig,
)


def load_config(path: str) -> AppConfig:
    """加载主配置文件并返回 `AppConfig`。

    功能描述:
        - 读取 YAML 主配置
        - 解析为强类型 Pydantic 配置对象
        - 将摄像头配置路径解析为绝对路径

    Args:
        path: 主配置文件路径。

    Returns:
        解析后的应用主配置对象。

    Raises:
        FileNotFoundError: 配置文件不存在时抛出。
        yaml.YAMLError: YAML 格式非法时抛出。
        pydantic.ValidationError: 配置字段不符合模型约束时抛出。
    """

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    task_cfg = TaskConfig.model_validate(data.get("task") or {})
    camera_cfg_path = Path(task_cfg.camera_config_path)
    if not camera_cfg_path.is_absolute():
        task_cfg.camera_config_path = str((cfg_path.parent / camera_cfg_path).resolve())

    output_cfg = OutputConfig.model_validate(data.get("output") or {})
    decoder_pre_cfg = DecoderPreprocessConfig.model_validate(
        data.get("preprocess_decoder") or {}
    )
    detector_cfg = DetectorConfig.model_validate(data.get("detector") or {})
    decoder_cfg = DecoderConfig.model_validate(data.get("decoder") or {})
    pipeline_cfg = PipelineConfig.model_validate(data.get("pipeline") or {})

    return AppConfig(
        task=task_cfg,
        detector=detector_cfg,
        pipeline=pipeline_cfg,
        preprocess_decoder=decoder_pre_cfg,
        decoder=decoder_cfg,
        output=output_cfg,
    )


def load_camera_config(path: str) -> CameraConfig:
    """加载摄像头配置文件并返回 `CameraConfig`。

    Args:
        path: 摄像头配置文件路径。

    Returns:
        解析后的摄像头配置对象。

    Raises:
        FileNotFoundError: 配置文件不存在时抛出。
        yaml.YAMLError: YAML 格式非法时抛出。
        pydantic.ValidationError: 配置字段不符合模型约束时抛出。
    """

    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"摄像头配置文件不存在: {cfg_path}")

    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return CameraConfig.model_validate(data)
