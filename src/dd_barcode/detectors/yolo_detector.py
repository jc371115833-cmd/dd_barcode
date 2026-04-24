
from typing import Any, Dict, List

from dd_barcode.core.entities import Detection


class YoloDetector:
    _model_cache: Dict[str, Any] = {}

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params = params or {}

    def detect(self, image: Any, context: Dict[str, Any]) -> List[Detection]:
        if image is None:
            return []

        weights = str(self.params.get("weights", "")).strip()
        if not weights:
            raise ValueError("detector.params.weights 不能为空（name=yolo 时必填）")

        device = self.params.get("device", None)
        model = self._get_model(weights, device)
        conf_thres = float(self.params.get("conf_thres", 0.25))
        iou_thres = float(self.params.get("iou_thres", 0.45))
        device = self.params.get("device", None)
        half = bool(self.params.get("half", False))
        imgsz = self.params.get("imgsz", 640)
        
        predict_kwargs = {
            "verbose": False,
            "conf": conf_thres,
            "iou": iou_thres,
            "half": half,
            "imgsz": imgsz,
        }
        if device is not None:
            predict_kwargs["device"] = device
            
        results = model(image, **predict_kwargs)
        if not results:
            return []

        names = getattr(results[0], "names", {}) or {}
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        # 使用 boxes.data 一次性将所有边界框信息从 GPU 拉取到 CPU
        # data 格式为 [x1, y1, x2, y2, conf, cls]
        boxes_data = boxes.data.cpu().numpy()

        dets: List[Detection] = []
        for row in boxes_data:
            x1, y1, x2, y2 = map(int, row[:4])
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w <= 0 or h <= 0:
                continue

            conf = float(row[4])
            cls_id = int(row[5])
            cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            dets.append(
                Detection(
                    bbox=(x1, y1, w, h),
                    score=conf,
                    class_id=cls_id,
                    class_name=str(cls_name),
                    meta={"xyxy": [x1, y1, x2, y2]},
                )
            )
        return dets

    @classmethod
    def _get_model(cls, weights: str, device: str | None = None):
        cache_key = f"{weights}_{device}" if device else weights
        if cache_key in cls._model_cache:
            return cls._model_cache[cache_key]
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("未安装 ultralytics，请先安装后再使用 yolo detector") from exc
        model = YOLO(weights)
        cls._model_cache[cache_key] = model
        return model
