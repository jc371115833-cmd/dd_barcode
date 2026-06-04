"""核心流水线编排器。"""

import time
from typing import Any, Dict, List, Optional

from dd_barcode.config import AppConfig
from dd_barcode.preprocess import run_decoder_preprocess

from .entities import DecodeResult, Detection, RunOutput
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
        self._decoder_instances: Dict[str, Any] = {}

        if config.task.mode in {"detect_only", "detect_decode"}:
            self.detector = detector_registry.build(
                config.detector.name,
                params=config.detector.params,
            )
        if config.task.mode in {"decode_only", "detect_decode"}:
            if self._use_decoder_router():
                for name in self._collect_decoder_names():
                    self._decoder_instances[name] = decoder_registry.build(
                        name,
                        params=config.decoder.params,
                    )
                self.decoder = self._decoder_instances.get(config.decoder.name)
            else:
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
            output.stats["decoder_detect_ms"] = 0.0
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
            output.stats["decoder_detect_ms"] = zxing_ms
            output.stats["zxing_detect_ms"] = zxing_ms
            output.stats["detect_ms"] = zxing_ms

        elif mode == "detect_decode":
            detect_start_ts = time.perf_counter()
            detections = self.detector.detect(image, context)
            yolo_ms = round((time.perf_counter() - detect_start_ts) * 1000, 2)
            output.detections = detections

            decode_start_ts = time.perf_counter()
            if self._use_decoder_router():
                output.decodes = self._decode_with_router(
                    image=image,
                    detections=detections,
                    context=context,
                )
            else:
                output.decodes = self.decoder.decode(image, rois=detections, context=context)
            zxing_ms = round((time.perf_counter() - decode_start_ts) * 1000, 2)

            output.stats["preprocess_ms"] = 0.0
            output.stats["preprocess_decoder_ms"] = 0.0
            output.stats["yolo_detect_ms"] = yolo_ms
            output.stats["decoder_detect_ms"] = zxing_ms
            output.stats["zxing_detect_ms"] = zxing_ms
            output.stats["detect_ms"] = round(yolo_ms + zxing_ms, 2)

        else:
            raise ValueError(f"不支持的 mode: {mode}")

        output.stats["total_ms"] = round((time.perf_counter() - start_ts) * 1000, 2)
        return output

    def _use_decoder_router(self) -> bool:
        """判断当前是否启用分类解码路由器。"""
        if self.config.task.mode != "detect_decode":
            return False
        router_cfg = self.config.pipeline.decoder_router
        return bool(router_cfg.enabled and router_cfg.routes)

    def _collect_decoder_names(self) -> List[str]:
        """收集分类路由中涉及的全部解码器名称。"""
        names = [self.config.decoder.name]
        router_cfg = self.config.pipeline.decoder_router
        if router_cfg.default_decoder:
            names.append(router_cfg.default_decoder)
        for route in router_cfg.routes.values():
            names.append(route.primary)
            names.extend(route.fallbacks)

        deduped: List[str] = []
        for name in names:
            normalized = str(name).strip()
            if normalized and normalized not in deduped:
                deduped.append(normalized)
        return deduped

    def _decode_with_router(
        self,
        image: Any,
        detections: List[Detection],
        context: Dict[str, Any],
    ) -> List[DecodeResult]:
        """按检测类别把 ROI 路由到不同解码器，并支持 fallback。"""
        routed_items: List[DecodeResult] = []
        route_context = dict(context)
        route_context["pipeline"] = self.config.pipeline.model_copy(
            update={"full_image_fallback": False}
        )

        for det in detections:
            decoder_chain = self._resolve_decoder_chain(det)
            for decoder_name in decoder_chain:
                decoder = self._decoder_instances.get(decoder_name)
                if decoder is None:
                    continue
                items = decoder.decode(image, rois=[det], context=route_context)
                if items:
                    routed_items.extend(items)
                    break

        routed_items = self._deduplicate_decode_results(routed_items)
        if routed_items or not bool(self.config.pipeline.full_image_fallback):
            return routed_items

        default_decoder_name = self._get_default_decoder_name()
        default_decoder = self._decoder_instances.get(default_decoder_name)
        if default_decoder is None:
            return routed_items
        full_image_items = default_decoder.decode(image, rois=None, context=context)
        return self._deduplicate_decode_results(routed_items + full_image_items)

    def _resolve_decoder_chain(self, det: Detection) -> List[str]:
        """根据检测类别和置信度，解析当前 ROI 应尝试的解码器顺序。"""
        router_cfg = self.config.pipeline.decoder_router
        fallback_chain = [self._get_default_decoder_name()]

        score = float(det.score or 0.0)
        if score < float(self.config.pipeline.prior_min_conf or 0.0):
            return fallback_chain

        class_name = str(det.class_name or "").strip().lower()
        if not class_name:
            return fallback_chain

        route = router_cfg.routes.get(class_name)
        if route is None:
            return fallback_chain

        names = [route.primary, *route.fallbacks]
        deduped: List[str] = []
        for name in names:
            normalized = str(name).strip()
            if normalized and normalized not in deduped:
                deduped.append(normalized)
        return deduped or fallback_chain

    def _get_default_decoder_name(self) -> str:
        """获取路由未命中时使用的默认解码器名称。"""
        router_cfg = self.config.pipeline.decoder_router
        return str(router_cfg.default_decoder or self.config.decoder.name).strip()

    @staticmethod
    def _deduplicate_decode_results(items: List[DecodeResult]) -> List[DecodeResult]:
        """跨解码器去重，避免同一结果重复写出。"""
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}:{item.bbox}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
