
import time
from typing import Any, Dict

from dd_barcode.config.schema import AppConfig
from dd_barcode.preprocess import run_decoder_preprocess, run_detector_preprocess

from .entities import RunOutput
from .registry import decoder_registry, detector_registry


class Orchestrator:
    """
    核心编排器，负责协调输入数据、预处理、检测器(Detector)与解码器(Decoder)的执行流程。
    支持三种模式: detect_only, decode_only, detect_decode。
    """
    def __init__(self, config: AppConfig) -> None:
        """
        初始化编排器。
        
        Args:
            config: 应用程序配置模型
        """
        self.config = config
        self.detector = detector_registry.build(config.detector.name, params=config.detector.params)
        self.decoder = decoder_registry.build(config.decoder.name, params=config.decoder.params)

    def run(self, image: Any = None, save_ctx: Dict[str, Any] = None) -> RunOutput:
        """
        执行主流程。
        
        Args:
            image: 输入的图像数组 (numpy.ndarray)
            save_ctx: 包含保存中间结果所需的上下文信息 (如 save_preprocess_steps, target_dir, file_name 等)
            
        Returns:
            RunOutput: 包含检测结果、解码结果和时间统计信息的输出对象
        """
        mode = self.config.mode
        context: Dict[str, Any] = {
            "pipeline": self.config.pipeline,
            "detector_preprocess": self.config.preprocess_detector,
            "decoder_preprocess": self.config.preprocess_decoder,
            "save_ctx": save_ctx,
        }
        out = RunOutput()
        t0 = time.perf_counter()

        if mode == "detect_only":
            t_pre = time.perf_counter()
            det_img = run_detector_preprocess(image, self.config.preprocess_detector, save_ctx=save_ctx)
            pre_ms = round((time.perf_counter() - t_pre) * 1000, 2)
            out.stats["preprocess_ms"] = pre_ms
            out.stats["preprocess_detector_ms"] = pre_ms
            out.stats["preprocess_decoder_ms"] = 0.0
            t_det = time.perf_counter()
            out.detections = self.detector.detect(det_img, context)
            yolo_ms = round((time.perf_counter() - t_det) * 1000, 2)
            out.stats["yolo_detect_ms"] = yolo_ms
            out.stats["zxing_detect_ms"] = 0.0
            out.stats["detect_ms"] = yolo_ms
        elif mode == "decode_only":
            t_pre = time.perf_counter()
            dec_img = run_decoder_preprocess(image, self.config.preprocess_decoder, save_ctx=save_ctx)
            pre_ms = round((time.perf_counter() - t_pre) * 1000, 2)
            out.stats["preprocess_ms"] = pre_ms
            out.stats["preprocess_detector_ms"] = 0.0
            out.stats["preprocess_decoder_ms"] = pre_ms
            t_det = time.perf_counter()
            out.decodes = self.decoder.decode(dec_img, rois=None, context=context)
            zxing_ms = round((time.perf_counter() - t_det) * 1000, 2)
            out.stats["yolo_detect_ms"] = 0.0
            out.stats["zxing_detect_ms"] = zxing_ms
            out.stats["detect_ms"] = zxing_ms
        elif mode == "detect_decode":
            t_pre_det = time.perf_counter()
            det_img = run_detector_preprocess(image, self.config.preprocess_detector, save_ctx=save_ctx)
            pre_det_ms = round((time.perf_counter() - t_pre_det) * 1000, 2)
            t_yolo = time.perf_counter()
            dets = self.detector.detect(det_img, context)
            yolo_ms = round((time.perf_counter() - t_yolo) * 1000, 2)
            out.detections = dets
            
            t_zxing = time.perf_counter()
            # 注意：detect_decode 模式下，全图不走 decoder_preprocess，而是在 ZxingDecoder 内部针对 ROI 单独执行
            out.decodes = self.decoder.decode(image, rois=dets, context=context)
            zxing_ms = round((time.perf_counter() - t_zxing) * 1000, 2)
            
            out.stats["preprocess_ms"] = pre_det_ms
            out.stats["preprocess_detector_ms"] = pre_det_ms
            # ROI预处理耗时算在 zxing_ms 里面，因为它是针对每个 ROI 分别处理的，不好拆分到全局的 preprocess_decoder_ms
            out.stats["preprocess_decoder_ms"] = 0.0
            out.stats["yolo_detect_ms"] = yolo_ms
            out.stats["zxing_detect_ms"] = zxing_ms
            out.stats["detect_ms"] = round(yolo_ms + zxing_ms, 2)
        else:
            raise ValueError(f"不支持的 mode: {mode}")

        out.stats["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out
