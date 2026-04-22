
from pathlib import Path
from typing import Any, Dict

import yaml

from .schema import (
    AppConfig,
    CameraConfig,
    CameraDisplayConfig,
    CameraOutputConfig,
    CameraSwitchConfig,
    DecoderConfig,
    DecoderPreprocessConfig,
    DetectorConfig,
    DetectorPreprocessConfig,
    InputConfig,
    OutputConfig,
    PipelineConfig,
    RuntimeConfig,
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
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"config 文件不存在: {cfg_path}")

    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    mode = data.get("mode", "detect_decode")
    if mode not in {"detect_only", "decode_only", "detect_decode"}:
        raise ValueError(f"mode 不合法: {mode}")

    camera_cfg = CameraSwitchConfig(**(data.get("camera") or {}))
    camera_cfg_path = Path(camera_cfg.config_path)
    if not camera_cfg_path.is_absolute():
        camera_cfg.config_path = str((cfg_path.parent / camera_cfg_path).resolve())

    input_cfg = InputConfig(**(data.get("input") or {"source": "test.jpg"}))
    # 相对路径按 config.yaml 所在目录解析，避免命令执行目录变化导致找不到文件
    src = Path(input_cfg.source)
    if not src.is_absolute():
        input_cfg.source = str((cfg_path.parent / src).resolve())
    output_cfg = OutputConfig(**(data.get("output") or {}))
    runtime_cfg = RuntimeConfig(**(data.get("runtime") or {}))

    detector_pre = DetectorPreprocessConfig(**(data.get("preprocess_detector") or {}))
    decoder_pre = DecoderPreprocessConfig(**(data.get("preprocess_decoder") or {}))

    detector_cfg = DetectorConfig(**(data.get("detector") or {}))
    decoder_cfg = DecoderConfig(**(data.get("decoder") or {}))
    pipeline_cfg = PipelineConfig(**(data.get("pipeline") or {}))

    return AppConfig(
        mode=mode,
        camera=camera_cfg,
        input=input_cfg,
        runtime=runtime_cfg,
        preprocess_detector=detector_pre,
        detector=detector_cfg,
        preprocess_decoder=decoder_pre,
        decoder=decoder_cfg,
        pipeline=pipeline_cfg,
        output=output_cfg,
    )


def load_camera_config(path: str) -> CameraConfig:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"camera config 文件不存在: {cfg_path}")

    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    display_cfg = CameraDisplayConfig(**(data.get("display") or {}))
    output_cfg = CameraOutputConfig(**(data.get("output") or {}))
    return CameraConfig(
        camera_index=int(data.get("camera_index", 0)),
        target_fps=data.get("target_fps", 30.0),
        max_frames=data.get("max_frames"),
        display=display_cfg,
        output=output_cfg,
    )
