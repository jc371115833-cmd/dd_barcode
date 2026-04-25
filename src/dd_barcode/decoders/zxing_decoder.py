"""ZXing 解码器实现。"""

from typing import Any, Dict, List, Optional, Tuple

from dd_barcode.core.entities import DecodeResult, Detection


class ZxingDecoder:
    """基于 `zxing-cpp` 的解码器实现。"""

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """初始化解码器。

        Args:
            params: 解码器私有参数。

        Returns:
            None。
        """

        self.params = params or {}

    def decode(
        self,
        image: Any,
        rois: Optional[List[Detection]],
        context: Dict[str, Any],
    ) -> List[DecodeResult]:
        """执行解码。

        Args:
            image: 输入图像。
            rois: 候选 ROI 列表；为 `None` 时直接进行全图解码。
            context: 运行上下文，包含 `pipeline`、`decoder_preprocess`
                和可选的保存上下文。

        Returns:
            解码结果列表。

        功能描述:
            - `decode_only` 模式下直接执行全图解码
            - `detect_decode` 模式下优先对检测到的 ROI 区域解码
            - 当 `pipeline.full_image_fallback=true` 且 ROI 未命中时，
              自动回退到整图补扫一次
        """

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
        return self._decode_image_with_scale(
            image=processed_image,
            offset_xy=(0, 0),
            symbols=self.params.get("symbols"),
        )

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
            symbols = self._resolve_symbols(det, context)

            all_items.extend(
                self._decode_image_with_scale(
                    image=processed_roi,
                    offset_xy=(x, y),
                    symbols=symbols,
                )
            )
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
        symbols: Optional[List[str]] = None,
    ) -> List[DecodeResult]:
        """在多尺度上尝试解码，命中后提前结束。"""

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

            all_items.extend(self._decode_once(scaled, scale, offset_xy, symbols=symbols))
            if all_items:
                break
        return self._deduplicate(all_items)

    def _decode_once(
        self,
        image: Any,
        scale: float,
        offset_xy: Tuple[int, int],
        symbols: Optional[List[str]] = None,
    ) -> List[DecodeResult]:
        """执行单次 ZXing 解码。"""

        try:
            import zxingcpp
        except ImportError:
            return []

        formats = zxingcpp.BarcodeFormat.All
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
        """将项目内部码制名称映射为 ZXing 常量名。"""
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
        """统一 ZXing 返回的码制名称。"""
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

    def _resolve_symbols(self, det: Detection, context: Dict[str, Any]) -> Optional[List[str]]:
        """
        结合 pipeline 类别先验和 decoder 默认 symbols，确定当前 ROI 的候选码制。

        优先级：
        1. 若启用 pipeline 且命中类别映射，则使用映射结果
        2. 否则回退到 decoder.params.symbols
        3. 若两者都没有，则返回 None（表示允许所有类型）
        """
        pipeline = context.get("pipeline")
        fallback_symbols = self.params.get("symbols")
        if pipeline is None or not bool(getattr(pipeline, "use_class_prior", False)):
            return fallback_symbols

        score = float(det.score or 0.0)
        prior_min_conf = float(getattr(pipeline, "prior_min_conf", 0.0) or 0.0)
        if score < prior_min_conf:
            return fallback_symbols

        class_name = str(det.class_name or "").strip().lower()
        if not class_name:
            return fallback_symbols

        class_symbol_map = getattr(pipeline, "class_symbol_map", {}) or {}
        mapped = class_symbol_map.get(class_name)
        if mapped:
            return list(mapped)
        return fallback_symbols

    @staticmethod
    def _deduplicate(items: List[DecodeResult]) -> List[DecodeResult]:
        """去重小工具：同类型、同文本、同位置的结果只保留一个。"""
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}:{item.bbox}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
