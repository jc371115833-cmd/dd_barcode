from typing import Any, Dict, List

from dd_barcode.core.entities import Detection


class YoloDetector:
    """
    【YOLO 检测器】
    它的任务是用 AI 模型（YOLO）在图片里找出条码/二维码的具体位置（画框）。
    它不负责读出条码里的文字，只负责告诉你“这里有个条码”。
    """
    # 这是一个缓存字典，用来保存已经加载过的模型，避免每次处理新图片都要重新加载模型，那样太慢了。
    _model_cache: Dict[str, Any] = {}

    def __init__(self, params: Dict[str, Any] | None = None) -> None:
        """
        初始化检测器。
        
        Args:
            params: 参数字典，里面包含了模型的路径(weights)、置信度阈值(conf_thres)等配置。
        """
        self.params = params or {}
        
        # ---------------------------------------------------------
        # 优化：在初始化时就提前把模型加载到内存（预热）
        # 这样处理第一张图片的时候就不会卡顿了
        # ---------------------------------------------------------
        weights = str(self.params.get("weights", "")).strip()
        device = self.params.get("device", None)
        if weights:
            # 如果配置了权重路径，直接调用内部助手把模型加载进缓存
            self._get_model(weights, device)

    def detect(self, image: Any, context: Dict[str, Any]) -> List[Detection]:
        """
        开始找条码！
        
        Args:
            image: 输入的图片数据
            context: 上下文信息
            
        Returns:
            List[Detection]: 返回一个列表，里面包含了所有找到的条码位置信息。
        """
        if image is None:
            return []

        # 1. 检查有没有配置模型权重文件的路径
        weights = str(self.params.get("weights", "")).strip()
        if not weights:
            raise ValueError("detector.params.weights 不能为空（name=yolo 时必填）")

        # 2. 获取其他参数（比如用 CPU 还是 GPU，置信度要多高）
        device = self.params.get("device", None)
        model = self._get_model(weights, device) # 此时模型一定已经静静地躺在缓存里了，直接秒拿！
        conf_thres = float(self.params.get("conf_thres", 0.25)) # 置信度阈值：AI 有多大把握才算数（默认25%）
        iou_thres = float(self.params.get("iou_thres", 0.45))   # IOU阈值：处理重叠框的参数
        half = bool(self.params.get("half", False))             # 是否使用半精度（能加速，但可能略微影响精度）
        imgsz = self.params.get("imgsz", 640)                   # 把图片缩放到多大送给 AI 看

        # 把这些参数打包成一个字典
        predict_kwargs = {
            "verbose": False, # 不要在控制台疯狂打印 YOLO 的日志
            "conf": conf_thres,
            "iou": iou_thres,
            "half": half,
            "imgsz": imgsz,
        }
        if device is not None:
            predict_kwargs["device"] = device
            
        # 3. 让 YOLO 模型看图片，找出框框！
        results = model(image, **predict_kwargs)
        if not results:
            return []

        # 获取类别名字的字典（比如 {0: 'qrcode', 1: 'barcode'}）
        names = getattr(results[0], "names", {}) or {}
        # 获取所有找到的框
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        # 4. 解析结果：把 YOLO 输出的复杂数据，转换成我们自己定义的 Detection 对象
        # 使用 boxes.data 一次性将所有边界框信息从 GPU 拉取到 CPU
        # data 的格式是一个列表，每一行是 [x1(左), y1(上), x2(右), y2(下), conf(置信度), cls(类别ID)]
        boxes_data = boxes.data.cpu().numpy()

        dets: List[Detection] = []
        for row in boxes_data:  # 遍历所有检测到的框
            # 提取坐标并计算宽高
            x1, y1, x2, y2 = map(int, row[:4])  # 提取边界框的坐标
            w = max(0, x2 - x1)
            h = max(0, y2 - y1)
            if w <= 0 or h <= 0:    # 过滤掉无效的框（比如负数宽高）
                continue

            # 提取置信度和类别
            conf = float(row[4])
            cls_id = int(row[5])
            cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            
            # 把结果装进我们的 Detection 对象里
            dets.append(
                Detection(
                    bbox=(x1, y1, w, h),
                    score=conf,
                    class_id=cls_id,
                    class_name=str(cls_name),
                    meta={"xyxy": [x1, y1, x2, y2]}, # 额外存一份原始坐标备用
                )
            )
        return dets

    @classmethod
    def _get_model(cls, weights: str, device: str | None = None):
        """
        这是一个内部小助手，专门负责加载 YOLO 模型。
        它会优先从缓存(cache)里拿，拿不到再去真正加载文件，非常聪明。
        """
        cache_key = f"{weights}_{device}" if device else weights
        if cache_key in cls._model_cache:
            return cls._model_cache[cache_key]
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("未安装 ultralytics，请先安装后再使用 yolo detector") from exc
        
        # 真正加载模型的地方
        model = YOLO(weights)
        cls._model_cache[cache_key] = model
        return model
