
from pathlib import Path
from typing import Any, Dict

import yaml

from .schema import (
    AppConfig,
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
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"config 文件不存在: {cfg_path}")

    data: Dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    mode = data.get("mode", "detect_decode")
    if mode not in {"detect_only", "decode_only", "detect_decode"}:
        raise ValueError(f"mode 不合法: {mode}")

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
        input=input_cfg,
        runtime=runtime_cfg,
        preprocess_detector=detector_pre,
        detector=detector_cfg,
        preprocess_decoder=decoder_pre,
        decoder=decoder_cfg,
        pipeline=pipeline_cfg,
        output=output_cfg,
    )
