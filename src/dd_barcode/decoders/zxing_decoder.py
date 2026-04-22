
from typing import Any, Dict, List, Optional, Tuple

from dd_barcode.core.entities import DecodeResult, Detection


class ZxingDecoder:
    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        self.params = params or {}

    def decode(self, image: Any, rois: Optional[List[Detection]], context: Dict[str, Any]) -> List[DecodeResult]:
        if image is None:
            return []
        if rois:
            return self._decode_rois(image, rois, context)
        return self._decode_full_image(image, context)

    def _decode_full_image(self, image: Any, context: Dict[str, Any]) -> List[DecodeResult]:
        # 全图解码时，也应该过一遍 decoder 预处理
        from dd_barcode.preprocess import run_decoder_preprocess
        processed_image = run_decoder_preprocess(image, context.get("decoder_preprocess"), save_ctx=context.get("save_ctx"))
        return self._decode_image_with_scale(image=processed_image, offset_xy=(0, 0))

    def _decode_rois(self, image: Any, rois: List[Detection], context: Dict[str, Any]) -> List[DecodeResult]:
        all_items: List[DecodeResult] = []
        for i, det in enumerate(rois):
            x, y, w, h = det.bbox
            if w <= 0 or h <= 0:
                continue
            roi = image[y : y + h, x : x + w]
            if roi is None or getattr(roi, "size", 0) == 0:
                continue
            
            # 对截取出的 ROI 进行单独的 decoder 预处理
            from dd_barcode.preprocess import run_decoder_preprocess
            save_ctx = context.get("save_ctx")
            if save_ctx:
                # 复制一份 save_ctx，修改 file_name 加上 roi_i 后缀以区分
                import copy
                from pathlib import Path
                roi_save_ctx = copy.deepcopy(save_ctx)
                p = Path(roi_save_ctx.get("file_name", "unknown.jpg"))
                roi_save_ctx["file_name"] = f"{p.stem}_roi{i}{p.suffix}"
            else:
                roi_save_ctx = None
                
            processed_roi = run_decoder_preprocess(roi, context.get("decoder_preprocess"), save_ctx=roi_save_ctx)

            all_items.extend(self._decode_image_with_scale(image=processed_roi, offset_xy=(x, y)))
        return self._deduplicate(all_items)

    def _decode_image_with_scale(self, image: Any, offset_xy: Tuple[int, int]) -> List[DecodeResult]:
        multi_scale = bool(self.params.get("multi_scale", False))
        scales = self.params.get("scales", [0.5, 1.0, 1.5])
        detect_scales = scales if multi_scale else [1.0]

        all_items: List[DecodeResult] = []
        for scale in detect_scales:
            if scale != 1.0:
                import cv2

                width = int(image.shape[1] * float(scale))
                height = int(image.shape[0] * float(scale))
                if width < 10 or height < 10:
                    continue
                scaled = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                scaled = image
            all_items.extend(self._decode_once(scaled, scale, offset_xy))
            if all_items and not multi_scale:
                break
        return self._deduplicate(all_items)

    def _decode_once(self, image: Any, scale: float, offset_xy: Tuple[int, int]) -> List[DecodeResult]:
        try:
            import zxingcpp
        except ImportError:
            return []

        formats = zxingcpp.BarcodeFormat.All
        symbols = self.params.get("symbols")
        if symbols:
            formats = getattr(zxingcpp.BarcodeFormat, "None")
            for s in symbols:
                try:
                    formats |= getattr(zxingcpp.BarcodeFormat, self._map_symbol_for_zxing(str(s)))
                except AttributeError:
                    continue

        items: List[DecodeResult] = []
        for res in zxingcpp.read_barcodes(image, formats=formats):
            pos = res.position
            xs = [pos.top_left.x, pos.top_right.x, pos.bottom_right.x, pos.bottom_left.x]
            ys = [pos.top_left.y, pos.top_right.y, pos.bottom_right.y, pos.bottom_left.y]
            x_min, y_min = min(xs), min(ys)
            x_max, y_max = max(xs), max(ys)
            rect = (x_min, y_min, x_max - x_min, y_max - y_min)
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
                    text=res.text,
                    code_type=self._normalize_zxing_type(str(res.format)),
                    bbox=rect,
                )
            )
        return items

    @staticmethod
    def _map_symbol_for_zxing(symbol: str) -> str:
        normalized = symbol.strip().upper()
        mapping = {
            "QRCODE": "QRCode",
            "QR_CODE": "QRCode",
            "DATA_MATRIX": "DataMatrix",
            "DATAMATRIX": "DataMatrix",
            "CODE128": "Code128",
            "CODE39": "Code39",
            "EAN13": "EAN13",
            "EAN8": "EAN8",
            "UPCA": "UPCA",
            "UPCE": "UPCE",
            "PDF417": "PDF417",
            "AZTEC": "Aztec",
        }
        return mapping.get(normalized, symbol)

    @staticmethod
    def _normalize_zxing_type(code_type: str) -> str:
        normalized = code_type.replace(" ", "").replace("-", "").upper()
        mapping = {
            "QRCODE": "QRCODE",
            "DATAMATRIX": "DATA_MATRIX",
            "CODE128": "CODE128",
            "CODE39": "CODE39",
            "EAN13": "EAN13",
            "EAN8": "EAN8",
            "UPCA": "UPCA",
            "UPCE": "UPCE",
            "PDF417": "PDF417",
            "AZTEC": "AZTEC",
        }
        return mapping.get(normalized, code_type.replace(" ", "_").upper())

    @staticmethod
    def _deduplicate(items: List[DecodeResult]) -> List[DecodeResult]:
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
