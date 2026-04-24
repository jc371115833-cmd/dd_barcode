from pathlib import Path
from typing import Any, Dict

import yaml

from .schema import (
    AppConfig,
    CameraConfig,
    DecoderConfig,
    DecoderPreprocessConfig,
    DetectorConfig,
    DetectorPreprocessConfig,
    OutputConfig,
    PipelineConfig,
    TaskConfig,
)


def load_config(path: str) -> AppConfig:
    """
    从指定路径加载主配置文件 (YAML)，并解析为 AppConfig 实体。
    同时会处理输入路径、摄像头配置路径等的相对转绝对逻辑。
    
    Args:
        path: 配置文件路径 (如 config.yaml)
        
    Returns:
        AppConfig: 解析后的配置实体对象
    """
    cfg_path = Path(path)   # 变成专业的路径对象，方便操作文件。
    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))   # 读取数据

    task_cfg = TaskConfig.model_validate(data.get("task"))
    output_cfg = OutputConfig.model_validate(data.get("output"))
    detector_pre = DetectorPreprocessConfig.model_validate(data.get("preprocess_detector"))
    decoder_pre = DecoderPreprocessConfig.model_validate(data.get("preprocess_decoder"))
    detector_cfg = DetectorConfig.model_validate(data.get("detector"))
    decoder_cfg = DecoderConfig.model_validate(data.get("decoder"))
    pipeline_cfg = PipelineConfig.model_validate(data.get("pipeline"))

    return AppConfig(
        task=task_cfg,
        preprocess_detector=detector_pre,
        detector=detector_cfg,
        pipeline=pipeline_cfg,
        preprocess_decoder=decoder_pre,
        decoder=decoder_cfg,
        output=output_cfg,
    )


def load_camera_config(path: str) -> CameraConfig:
    cfg_path = Path(path)
    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        
    return CameraConfig.model_validate(data)
