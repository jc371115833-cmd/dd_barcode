from typing import Any, Dict, List, Optional, Tuple

from dd_barcode.core.entities import DecodeResult, Detection


class ZxingDecoder:
    """
    【ZXing 解码器】
    它的任务是盯着一张图片（或图片的一部分），把它上面的黑白条纹/方块“翻译”成人类能看懂的文字（比如网址、序列号）。
    """
    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """
        初始化解码器。
        
        Args:
            params: 配置参数（比如要不要尝试不同的缩放比例来解码，要解码哪种类型的码）
        """
        self.params = params or {}

    def decode(self, image: Any, rois: Optional[List[Detection]], context: Dict[str, Any]) -> List[DecodeResult]:
        """
        开始解码！
        
        Args:
            image: 原始大图片
            rois: Regions of Interest (感兴趣区域)。如果前面 YOLO 已经找出了条码的位置框，就会传进这里。
            context: 上下文信息
            
        Returns:
            List[DecodeResult]: 解码出来的文字结果列表。
        """
        if image is None:
            return []
        
        # 如果传了框框(rois)进来，我们就只去解码这些框里的内容（速度快，准确率高）
        if rois:
            return self._decode_rois(image, rois, context)
        # 如果没有传框框，那我们就只能硬着头皮去全图扫一遍了
        return self._decode_full_image(image, context)

    def _decode_full_image(self, image: Any, context: Dict[str, Any]) -> List[DecodeResult]:
        """内部方法：全图盲扫解码"""
        # 全图解码时，也应该过一遍 decoder 预处理（比如把图片变黑白、增强对比度）
        from dd_barcode.preprocess import run_decoder_preprocess
        processed_image = run_decoder_preprocess(image, context.get("decoder_preprocess"), save_ctx=context.get("save_ctx"))
        # 偏移量是 (0,0) 因为是全图
        return self._decode_image_with_scale(image=processed_image, offset_xy=(0, 0))

    def _decode_rois(self, image: Any, rois: List[Detection], context: Dict[str, Any]) -> List[DecodeResult]:
        """内部方法：只解码指定的局部区域（被框出来的区域）"""
        all_items: List[DecodeResult] = []
        for i, det in enumerate(rois):
            # 1. 把这个条码从小图里“抠”出来 (ROI)
            x, y, w, h = det.bbox
            if w <= 0 or h <= 0:
                continue
            roi = image[y : y + h, x : x + w] # numpy的切片操作，相当于抠图
            if roi is None or getattr(roi, "size", 0) == 0:
                continue
            
            # 2. 对抠出来的这张小图，单独做一次预处理（洗洗干净）
            from dd_barcode.preprocess import run_decoder_preprocess
            save_ctx = context.get("save_ctx")  # 从上下文获取保存调试图片的上下文
            if save_ctx:
                # 如果开启了保存调试图片，这里给小图取个独立的名字
                import copy
                from pathlib import Path
                roi_save_ctx = copy.deepcopy(save_ctx)
                p = Path(roi_save_ctx.get("file_name", "unknown.jpg"))
                roi_save_ctx["file_name"] = f"{p.stem}_roi{i}{p.suffix}"
            else:
                roi_save_ctx = None
                
            processed_roi = run_decoder_preprocess(roi, context.get("decoder_preprocess"), save_ctx=roi_save_ctx)

            # 3. 真正去解码这块小图
            # 注意传入了 offset_xy=(x,y)，这样算出来的坐标才能对应回原来大图的位置
            all_items.extend(self._decode_image_with_scale(image=processed_roi, offset_xy=(x, y)))
            
        # 4. 把重复的结果去掉（有时候同一个码可能被解出两次）
        return self._deduplicate(all_items)

    def _decode_image_with_scale(self, image: Any, offset_xy: Tuple[int, int]) -> List[DecodeResult]:
        """内部方法：尝试放大或缩小图片来解码（有时候图片太糊，放大一点就能解开了）"""
        multi_scale = bool(self.params.get("multi_scale", False))
        scales = self.params.get("scales", [0.5, 1.0, 1.5])
        detect_scales = scales if multi_scale else [1.0] # 如果没开启多尺度，就只用原图大小(1.0)

        all_items: List[DecodeResult] = []
        for scale in detect_scales:
            if scale != 1.0:
                import cv2
                # 根据比例重新调整图片大小
                width = int(image.shape[1] * float(scale))
                height = int(image.shape[0] * float(scale))
                if width < 10 or height < 10:   # 过滤掉无效的图片大小（比如负数宽高）
                    continue
                scaled = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            else:
                scaled = image
                
            # 尝试去读！
            all_items.extend(self._decode_once(scaled, scale, offset_xy))
            # 只要读出来一次，就不再试别的缩放比例了，节省时间
            if all_items:
                break
        return self._deduplicate(all_items)

    def _decode_once(self, image: Any, scale: float, offset_xy: Tuple[int, int]) -> List[DecodeResult]:
        """最底层的解码逻辑：真正调用 C++ 的 ZXing 库来干活的地方"""
        try:
            import zxingcpp
        except ImportError:
            return []

        # 默认允许读取所有格式的条码
        formats = zxingcpp.BarcodeFormat.All
        # 如果用户指定了只读某几种码（比如只读二维码），就在这里过滤
        symbols = self.params.get("symbols")
        if symbols:
            formats = getattr(zxingcpp.BarcodeFormat, "None")
            for s in symbols:
                try:
                    formats |= getattr(zxingcpp.BarcodeFormat, self._map_symbol_for_zxing(str(s)))
                except AttributeError:
                    continue

        items: List[DecodeResult] = []
        # 调用 ZXing 的底层 API
        for res in zxingcpp.read_barcodes(image, formats=formats):
            pos = res.position
            # 获取码的四个角坐标
            xs = [pos.top_left.x, pos.top_right.x, pos.bottom_right.x, pos.bottom_left.x]
            ys = [pos.top_left.y, pos.top_right.y, pos.bottom_right.y, pos.bottom_left.y]
            # 算出一个正正方方的外接矩形框
            x_min, y_min = min(xs), min(ys)
            x_max, y_max = max(xs), max(ys)
            rect = (x_min, y_min, x_max - x_min, y_max - y_min)
            
            # 如果刚才图片被缩放过，现在要把坐标按比例缩放回去
            if scale != 1.0:
                rect = (
                    int(rect[0] / scale),
                    int(rect[1] / scale),
                    int(rect[2] / scale),
                    int(rect[3] / scale),
                )
            # 加上大图的偏移量，得到在大图上的真实坐标
            ox, oy = offset_xy
            rect = (rect[0] + ox, rect[1] + oy, rect[2], rect[3])
            
            # 把结果包装成我们定义的 DecodeResult 对象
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
        """把我们写的类别名，转换成 ZXing 能听懂的常量名"""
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
        """把 ZXing 返回的类别名，规范化成我们系统里统一的写法"""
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
        """去重小工具：如果文本一样、类型也一样，就只保留一个"""
        seen: Dict[str, DecodeResult] = {}
        for item in items:
            key = f"{item.code_type}:{item.text}"
            if key not in seen:
                seen[key] = item
        return list(seen.values())
