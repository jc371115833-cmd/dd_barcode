"""YOLO 检测器实现。"""

from typing import Any, Dict, List

from dd_barcode.core.entities import Detection


class YoloDetector:
    """基于 Ultralytics YOLO 的检测器实现。"""

    _model_cache: Dict[str, Any] = {}

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """初始化检测器并按需预热模型。

        Args:
            params: 检测器私有参数。

        Returns:
            None。

        Raises:
            RuntimeError: `ultralytics` 未安装时可能在预热阶段抛出。
        """

        self.params = params or {}
        weights = str(self.params.get("weights", "")).strip()
        device = self.params.get("device")
        if weights:
            model = self._get_model(weights, device)
            # ---- 新增：执行真正的模型预热 ----
            print("[INFO] 开始预热模型(如果想要加速检测请开启预热，如果想启动快的话请关闭)")
            try:
                import numpy as np
                imgsz = self.params.get("imgsz", 640)
                if isinstance(imgsz, list) and len(imgsz) > 0:
                    h, w = int(imgsz[0]), int(imgsz[-1])
                else:
                    h = w = int(imgsz)
                
                # 构造一张全黑的 numpy 图像，模拟第一帧输入
                dummy_img = np.zeros((h, w, 3), dtype=np.uint8)
                half = bool(self.params.get("half", False))
                # 触发 CUDA 显存分配和 Cudnn 初始化
                model(dummy_img, verbose=False, half=half, device=device)
                print("[INFO] 模型预热成功")
            except Exception as e:
                print(f"[INFO] 模型预热失败，将在处理第一帧时自动初始化: {e}")

    def detect(self, image: Any, context: Dict[str, Any]) -> List[Detection]:
        """执行检测并返回结构化检测框。

        Args:
            image: 输入图像。
            context: 运行上下文，当前实现未直接使用，保留给后续扩展。

        Returns:
            检测结果列表。

        Raises:
            ValueError: 未配置模型权重时抛出。
            RuntimeError: `ultralytics` 未安装时抛出。
        """

        if image is None:
            return []

        weights = str(self.params.get("weights", "")).strip()
        if not weights:
            raise ValueError("detector.params.weights 不能为空（name=yolo 时必填）")

        device = self.params.get("device")
        model = self._get_model(weights, device)
        conf_thres = float(self.params.get("conf_thres", 0.25))
        iou_thres = float(self.params.get("iou_thres", 0.45))
        half = bool(self.params.get("half", False))
        imgsz = self.params.get("imgsz", 640)
        max_det = self.params.get("max_det")

        predict_kwargs = {
            "verbose": False,
            "conf": conf_thres,
            "iou": iou_thres,
            "half": half,
            "imgsz": imgsz,
        }
        if max_det is not None:
            predict_kwargs["max_det"] = int(max_det)
        if device is not None:
            predict_kwargs["device"] = device

        results = model(image, **predict_kwargs)
        if not results:
            return []

        names = getattr(results[0], "names", {}) or {}
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        boxes_data = boxes.data.cpu().numpy()
        detections: List[Detection] = []
        for row in boxes_data:
            x1, y1, x2, y2 = map(int, row[:4])
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w <= 0 or h <= 0:
                continue

            cls_id = int(row[5])
            cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            detections.append(
                Detection(
                    bbox=(x1, y1, w, h),
                    score=float(row[4]),
                    class_id=cls_id,
                    class_name=str(cls_name),
                    meta={"xyxy": [x1, y1, x2, y2]},
                )
            )
        return detections

    @classmethod
    def _get_model(cls, weights: str, device: str | None = None):
        """从缓存获取模型，必要时加载并缓存。

        Args:
            weights: 模型权重路径。
            device: 推理设备标识。

        Returns:
            已加载的 YOLO 模型实例。

        Raises:
            RuntimeError: `ultralytics` 未安装时抛出。
        """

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
