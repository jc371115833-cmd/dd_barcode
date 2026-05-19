"""OpenCV QRCodeDetector 解码器实现。"""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dd_barcode.core.entities import DecodeResult, Detection


class OpenCVQrDecoder:
    """基于 OpenCV `QRCodeDetector` 的二维码解码器实现。"""

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """初始化解码器。"""
        self.params = params or {}
        self.detector = cv2.QRCodeDetector()

    def decode(
        self,
        image: Any,
        rois: Optional[List[Detection]],
        context: Dict[str, Any],
    ) -> List[DecodeResult]:
        """执行解码。"""
        if image is None:
            return []

        if rois:
            roi_items = self._decode_rois(image, rois, context)
            if roi_items or not self._should_run_full_image_fallback(context):
                return roi_items
            return self._decode_full_image(image, context)
        return self._decode_full_image(image, context)

    def _decode_full_image(self, image: Any, context: Dict[str, Any]) -> List[DecodeResult]:
        """执行全图解码。"""
        from dd_barcode.preprocess import run_decoder_preprocess

        processed_image = run_decoder_preprocess(
            image,
            context.get("decoder_preprocess"),
            save_ctx=context.get("save_ctx"),
        )
        return self._decode_image_with_scale(processed_image, (0, 0))

    def _decode_rois(
        self,
        image: Any,
        rois: List[Detection],
        context: Dict[str, Any],
    ) -> List[DecodeResult]:
        """执行 ROI 解码。"""
        all_items: List[DecodeResult] = []
        for i, det in enumerate(rois):
            x, y, w, h = det.bbox
            if w <= 0 or h <= 0:
                continue
            roi = image[y : y + h, x : x + w]
            if roi is None or getattr(roi, "size", 0) == 0:
                continue

            from dd_barcode.preprocess import run_decoder_preprocess

            save_ctx = context.get("save_ctx")
            if save_ctx:
                import copy
                from pathlib import Path

                roi_save_ctx = copy.deepcopy(save_ctx)
                p = Path(roi_save_ctx.get("file_name", "unknown.jpg"))
                roi_save_ctx["file_name"] = f"{p.stem}_roi{i}{p.suffix}"
            else:
                roi_save_ctx = None

            processed_roi = run_decoder_preprocess(
                roi,
                context.get("decoder_preprocess"),
                save_ctx=roi_save_ctx,
            )
            all_items.extend(self._decode_image_with_scale(processed_roi, (x, y)))
        return self._deduplicate(all_items)

    @staticmethod
    def _should_run_full_image_fallback(context: Dict[str, Any]) -> bool:
        """判断 detect_decode 模式下是否允许在 ROI 失败后整图补扫。"""
        pipeline = context.get("pipeline")
        if pipeline is None:
            return False
        return bool(getattr(pipeline, "full_image_fallback", False))

    def _decode_image_with_scale(
        self,
        image: Any,
        offset_xy: Tuple[int, int],
    ) -> List[DecodeResult]:
        """在多尺度上尝试解码，命中后提前结束。"""
        multi_scale = bool(self.params.get("multi_scale", False))
        scales = self.params.get("scales", [0.5, 1.0, 1.5])
        detect_scales = scales if multi_scale else [1.0]

        all_items: List[DecodeResult] = []
        for scale in detect_scales:
            if scale != 1.0:
                width = int(image.shape[1] * float(scale))
                height = int(image.shape[0] * float(scale))
                if width < 10 or height < 10:
                    continue
                scaled = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                scaled = image

            all_items.extend(self._decode_once(scaled, scale, offset_xy))
            if all_items:
                break
        return self._deduplicate(all_items)

    def _decode_once(
        self,
        image: Any,
        scale: float,
        offset_xy: Tuple[int, int],
    ) -> List[DecodeResult]:
        """执行单次 OpenCV 二维码解码。"""
        items: List[DecodeResult] = []

        try:
            ok, decoded_info, points, _ = self.detector.detectAndDecodeMulti(image)
        except Exception:
            ok, decoded_info, points = False, (), None

        if not ok or points is None:
            try:
                text, pts, _ = self.detector.detectAndDecode(image)
            except Exception as exc:
                print(f"[DEBUG] OpenCV QR decode failed: {exc}")
                return []
            if text and pts is not None:
                decoded_info = [text]
                points = [pts]
            else:
                return []

        for text, pts in zip(decoded_info, points):
            if not text or pts is None:
                continue
            pts_arr = self._normalize_points(pts)
            if pts_arr is None:
                continue
            xs = [float(pt[0]) for pt in pts_arr]
            ys = [float(pt[1]) for pt in pts_arr]
            x_min, y_min = int(min(xs)), int(min(ys))
            x_max, y_max = int(max(xs)), int(max(ys))
            rect = (x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min))

            if scale != 1.0:
                rect = (
                    int(rect[0] / scale),
                    int(rect[1] / scale),
                    int(rect[2] / scale),
                    int(rect[3] / scale),
                )

            ox, oy = offset_xy
            rect = (rect[0] + ox, rect[1] + oy, rect[2], rect[3])
            items.append(
                DecodeResult(
                    text=str(text),
                    code_type="QRCODE",
                    bbox=rect,
                )
            )
        return items

    @staticmethod
    def _normalize_points(pts: Any) -> Optional[np.ndarray]:
        """将 OpenCV 返回的角点统一为 `(N, 2)` 形状。"""
        arr = np.asarray(pts, dtype=np.float32)
        if arr.size < 8:
            return None
        arr = arr.reshape(-1, 2)
        if arr.shape[0] < 4:
            return None
        return arr

    @staticmethod
    def _deduplicate(items: List[DecodeResult]) -> List[DecodeResult]:
        """去重小工具：同类型、同文本、同位置的结果只保留一个。"""
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}:{item.bbox}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
