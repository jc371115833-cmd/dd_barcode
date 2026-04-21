
import time
from typing import Any, Dict

from yolozxing_modular.config.schema import AppConfig
from yolozxing_modular.preprocess import run_decoder_preprocess, run_detector_preprocess

from .entities import RunOutput
from .registry import decoder_registry, detector_registry


class Orchestrator:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detector = detector_registry.build(config.detector.name, params=config.detector.params)
        self.decoder = decoder_registry.build(config.decoder.name, params=config.decoder.params)

    def run(self, image: Any = None) -> RunOutput:
        mode = self.config.mode
        context: Dict[str, Any] = {
            "pipeline": self.config.pipeline,
            "detector_preprocess": self.config.preprocess_detector,
            "decoder_preprocess": self.config.preprocess_decoder,
        }
        out = RunOutput()
        t0 = time.perf_counter()

        if mode == "detect_only":
            t_pre = time.perf_counter()
            det_img = run_detector_preprocess(image, self.config.preprocess_detector)
            out.stats["preprocess_ms"] = round((time.perf_counter() - t_pre) * 1000, 2)
            t_det = time.perf_counter()
            out.detections = self.detector.detect(det_img, context)
            out.stats["detect_ms"] = round((time.perf_counter() - t_det) * 1000, 2)
        elif mode == "decode_only":
            t_pre = time.perf_counter()
            dec_img = run_decoder_preprocess(image, self.config.preprocess_decoder)
            out.stats["preprocess_ms"] = round((time.perf_counter() - t_pre) * 1000, 2)
            t_det = time.perf_counter()
            out.decodes = self.decoder.decode(dec_img, rois=None, context=context)
            out.stats["detect_ms"] = round((time.perf_counter() - t_det) * 1000, 2)
        elif mode == "detect_decode":
            t_pre = time.perf_counter()
            det_img = run_detector_preprocess(image, self.config.preprocess_detector)
            dets = self.detector.detect(det_img, context)
            out.detections = dets
            out.stats["preprocess_ms"] = round((time.perf_counter() - t_pre) * 1000, 2)
            t_det = time.perf_counter()
            dec_img = run_decoder_preprocess(image, self.config.preprocess_decoder)
            out.decodes = self.decoder.decode(dec_img, rois=dets, context=context)
            out.stats["detect_ms"] = round((time.perf_counter() - t_det) * 1000, 2)
        else:
            raise ValueError(f"不支持的 mode: {mode}")

        out.stats["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out
