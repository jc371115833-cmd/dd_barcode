"""核心流水线编排器。"""

import time
from typing import Any, Dict, Optional

from dd_barcode.config import AppConfig
from dd_barcode.preprocess import run_decoder_preprocess

from .entities import RunOutput
from .registry import decoder_registry, detector_registry


class Orchestrator:
    """编排单张图像的检测与解码流程。"""

    def __init__(self, config: AppConfig) -> None:
        """初始化编排器并按模式装配所需组件。

        Args:
            config: 应用主配置。

        Returns:
            None。

        Raises:
            KeyError: 配置中引用了未注册的检测器或解码器时抛出。
        """

        self.config = config
        self.detector: Optional[Any] = None
        self.decoder: Optional[Any] = None

        if config.task.mode in {"detect_only", "detect_decode"}:
            self.detector = detector_registry.build(
                config.detector.name,
                params=config.detector.params,
            )
        if config.task.mode in {"decode_only", "detect_decode"}:
            self.decoder = decoder_registry.build(
                config.decoder.name,
                params=config.decoder.params,
            )

    def run(self, image: Any = None, save_ctx: Optional[Dict[str, Any]] = None) -> RunOutput:
        """处理单张图像并返回结构化结果。

        功能描述:
            - 根据 `task.mode` 选择检测、解码或组合模式
            - 将运行上下文传递给检测器、解码器和预处理模块
            - 汇总本次处理的阶段耗时

        Args:
            image: 输入图像，通常为 OpenCV 读取的 `numpy.ndarray`，格式为
                `BGR`，形状通常是 `(H, W, 3)`。传入 `None` 时不会报错，
                但下游组件通常会返回空结果。
            save_ctx: 保存中间调试图的上下文，可包含
                `save_preprocess_steps`、`target_dir`、`file_name` 等字段。

        Returns:
            `RunOutput` 对象，包含：
            - `detections`: 检测框列表
            - `decodes`: 解码结果列表
            - `stats`: 各阶段耗时统计

        Raises:
            ValueError: `task.mode` 不是受支持的模式时抛出。
        """

        mode = self.config.task.mode
        context: Dict[str, Any] = {
            "pipeline": self.config.pipeline,
            "decoder_preprocess": self.config.preprocess_decoder,
            "save_ctx": save_ctx,
        }

        output = RunOutput()
        start_ts = time.perf_counter()

        if mode == "detect_only":
            detect_start_ts = time.perf_counter()
            output.detections = self.detector.detect(image, context)
            yolo_ms = round((time.perf_counter() - detect_start_ts) * 1000, 2)

            output.stats["preprocess_ms"] = 0.0
            output.stats["preprocess_decoder_ms"] = 0.0
            output.stats["yolo_detect_ms"] = yolo_ms
            output.stats["zxing_detect_ms"] = 0.0
            output.stats["detect_ms"] = yolo_ms

        elif mode == "decode_only":
            preprocess_start_ts = time.perf_counter()
            decode_image = run_decoder_preprocess(
                image,
                self.config.preprocess_decoder,
                save_ctx=save_ctx,
            )
            preprocess_ms = round(
                (time.perf_counter() - preprocess_start_ts) * 1000,
                2,
            )

            decode_start_ts = time.perf_counter()
            output.decodes = self.decoder.decode(decode_image, rois=None, context=context)
            zxing_ms = round((time.perf_counter() - decode_start_ts) * 1000, 2)

            output.stats["preprocess_ms"] = preprocess_ms
            output.stats["preprocess_decoder_ms"] = preprocess_ms
            output.stats["yolo_detect_ms"] = 0.0
            output.stats["zxing_detect_ms"] = zxing_ms
            output.stats["detect_ms"] = zxing_ms

        elif mode == "detect_decode":
            detect_start_ts = time.perf_counter()
            detections = self.detector.detect(image, context)
            yolo_ms = round((time.perf_counter() - detect_start_ts) * 1000, 2)
            output.detections = detections

            decode_start_ts = time.perf_counter()
            output.decodes = self.decoder.decode(image, rois=detections, context=context)
            zxing_ms = round((time.perf_counter() - decode_start_ts) * 1000, 2)

            output.stats["preprocess_ms"] = 0.0
            output.stats["preprocess_decoder_ms"] = 0.0
            output.stats["yolo_detect_ms"] = yolo_ms
            output.stats["zxing_detect_ms"] = zxing_ms
            output.stats["detect_ms"] = round(yolo_ms + zxing_ms, 2)

        else:
            raise ValueError(f"不支持的 mode: {mode}")

        output.stats["total_ms"] = round((time.perf_counter() - start_ts) * 1000, 2)
        return output
