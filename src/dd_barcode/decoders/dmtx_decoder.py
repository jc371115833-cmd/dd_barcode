"""DataMatrix 解码器实现 (基于 pylibdmtx)。"""

from typing import Any, Dict, List, Optional

from dd_barcode.core.entities import DecodeResult, Detection


class DmtxDecoder:
    """基于 `pylibdmtx` 的 DataMatrix 解码器实现。"""

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """初始化解码器。"""
        self.params = params or {}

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
            all_items.extend(self._decode_once(processed_roi, offset_xy=(x, y)))
            
        return self._deduplicate(all_items)

    @staticmethod
    def _should_run_full_image_fallback(context: Dict[str, Any]) -> bool:
        pipeline = context.get("pipeline")
        if pipeline is None:
            return False
        return bool(getattr(pipeline, "full_image_fallback", False))

    def _decode_once(self, image: Any, offset_xy: tuple[int, int]) -> List[DecodeResult]:
        """单次调用 pylibdmtx 解码。"""
        try:
            from pylibdmtx.pylibdmtx import decode
        except ImportError:
            print("[WARNING] pylibdmtx 未安装，无法使用 dmtx 解码器。请运行: pip install pylibdmtx")
            return []

        # timeout 为 None 表示不限制时间，但对于复杂图像建议给个限制（如 500ms）
        timeout = self.params.get("timeout", 500) 
        items: List[DecodeResult] = []
        
        try:
            results = decode(image, timeout=timeout)
            for res in results:
                # 解析文本
                text = res.data.decode("utf-8", errors="ignore")
                # rect 是一个具名元组 Rect(left, top, width, height)
                rect = res.rect 
                
                ox, oy = offset_xy
                bbox = (rect.left + ox, rect.top + oy, rect.width, rect.height)
                
                items.append(
                    DecodeResult(
                        text=text,
                        code_type="DATA_MATRIX",
                        bbox=bbox,
                    )
                )
        except Exception as e:
            print(f"[DEBUG] pylibdmtx decode failed: {e}")
            
        return items

    @staticmethod
    def _deduplicate(items: List[DecodeResult]) -> List[DecodeResult]:
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}:{item.bbox}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
