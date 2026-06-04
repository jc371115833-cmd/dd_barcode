"""WeChat QR Code 解码器实现。"""

import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from dd_barcode.core.entities import DecodeResult, Detection


class WeChatDecoder:
    """基于 OpenCV 微信扫码引擎的解码器实现。"""

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """初始化微信解码器并按需下载模型文件。"""
        self.params = params or {}
        self.model_dir = self.params.get("model_dir", "models/wechat_qrcode")
        self._ensure_models()
        self._init_detector()

    def _ensure_models(self) -> None:
        """确保微信扫码引擎的模型文件已下载。"""
        os.makedirs(self.model_dir, exist_ok=True)
        base_url = "https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode/"
        files = [
            "detect.prototxt",
            "detect.caffemodel",
            "sr.prototxt",
            "sr.caffemodel",
        ]
        
        self.models_exist = True
        for file_name in files:
            file_path = os.path.join(self.model_dir, file_name)
            if not os.path.exists(file_path):
                print(f"[INFO] 正在下载微信扫码引擎模型文件: {file_name}...")
                try:
                    urllib.request.urlretrieve(base_url + file_name, file_path)
                except Exception as e:
                    print(f"[WARNING] 模型 {file_name} 下载失败，将使用基础模式。({e})")
                    self.models_exist = False
                    break

    def _init_detector(self) -> None:
        """初始化微信扫码引擎实例。"""
        if self.models_exist:
            self.detector = cv2.wechat_qrcode_WeChatQRCode(
                os.path.join(self.model_dir, "detect.prototxt"),
                os.path.join(self.model_dir, "detect.caffemodel"),
                os.path.join(self.model_dir, "sr.prototxt"),
                os.path.join(self.model_dir, "sr.caffemodel"),
            )
        else:
            self.detector = cv2.wechat_qrcode_WeChatQRCode()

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
        return self._decode_once(processed_image, offset_xy=(0, 0))

    def _decode_rois(
        self,
        image: Any,
        rois: List[Detection],
        context: Dict[str, Any],
    ) -> List[DecodeResult]:
        """执行 ROI 解码。"""
        all_items: List[DecodeResult] = []
        for i, det in enumerate(rois):
            # 微信扫码引擎主要针对 QR Code，这里可以做一个快速过滤
            # 但为了通用性，我们还是尝试解码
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
            all_items.extend(self._decode_once(processed_roi, offset_xy=(x, y)))
            
        return self._deduplicate(all_items)

    @staticmethod
    def _should_run_full_image_fallback(context: Dict[str, Any]) -> bool:
        pipeline = context.get("pipeline")
        if pipeline is None:
            return False
        return bool(getattr(pipeline, "full_image_fallback", False))

    def _decode_once(self, image: Any, offset_xy: tuple[int, int]) -> List[DecodeResult]:
        """单次调用微信引擎解码。"""
        items: List[DecodeResult] = []
        try:
            # detectAndDecode 返回: res (解码文本列表), points (四个角点坐标列表)
            res, points = self.detector.detectAndDecode(image)
            for i, text in enumerate(res):
                if not text:
                    continue
                pts = points[i]
                # pts 形状为 (4, 2)
                xs = [pt[0] for pt in pts]
                ys = [pt[1] for pt in pts]
                x_min, y_min = int(min(xs)), int(min(ys))
                x_max, y_max = int(max(xs)), int(max(ys))
                
                ox, oy = offset_xy
                rect = (x_min + ox, y_min + oy, max(1, x_max - x_min), max(1, y_max - y_min))

                items.append(
                    DecodeResult(
                        text=text,
                        code_type="QRCODE",
                        bbox=rect,
                    )
                )
        except Exception as e:
            print(f"[DEBUG] WeChat QR Code decode failed: {e}")
        return items

    @staticmethod
    def _deduplicate(items: List[DecodeResult]) -> List[DecodeResult]:
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}:{item.bbox}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
