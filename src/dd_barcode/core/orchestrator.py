import time
from typing import Any, Dict

from dd_barcode.config.schema import AppConfig
from dd_barcode.preprocess import run_decoder_preprocess, run_detector_preprocess

from .entities import RunOutput
from .registry import decoder_registry, detector_registry


class Orchestrator:
    """
    【核心大管家】编排器 (Orchestrator)
    它的作用是把各个零部件组装起来，控制整个流水线：
    收到图片 -> 预处理 -> 交给 AI 找条码(Detector) -> 交给解码器读文字(Decoder) -> 输出最终结果。
    """
    def __init__(self, config: AppConfig) -> None:
        """
        初始化大管家。
        
        Args:
            config: 用户或者系统传进来的配置信息 (包含了要用哪个模型，怎么处理图片等)
        """
        self.config = config
        # 根据配置，去注册中心(registry)里把指定的“检测器”造出来（比如 yolo）
        self.detector = detector_registry.build(config.detector.name, params=config.detector.params)
        # 根据配置，去注册中心(registry)里把指定的“解码器”造出来（比如 zxing）
        self.decoder = decoder_registry.build(config.decoder.name, params=config.decoder.params)

    def run(self, image: Any = None, save_ctx: Dict[str, Any] = None) -> RunOutput:
        """
        干活的主函数。外界调用这个函数来处理一张图片。
        
        Args:
            image: 输入的图片数据 (通常是 OpenCV 读取的 numpy 数组)
            save_ctx: 保存中间调试图片的上下文（比如存到哪个文件夹，叫什么名字）
            
        Returns:
            RunOutput: 最终的检测和解码结果
        """
        # 获取当前的工作模式
        mode = self.config.mode
        
        # 准备一个上下文信息，传给后面的工人（检测器、解码器）用
        context: Dict[str, Any] = {
            "pipeline": self.config.pipeline, # 是否启用了某些特殊的流水线优化
            "detector_preprocess": self.config.preprocess_detector, # 检测前的图片处理规则
            "decoder_preprocess": self.config.preprocess_decoder,   # 解码前的图片处理规则
            "save_ctx": save_ctx, # 保存调试图的参数
        }
        
        # 准备一个空的输出盒子，后面用来装结果
        out = RunOutput()
        
        # 记录程序开始的时间（用来算耗时）
        t0 = time.perf_counter()

        # 模式1：只找位置，不读文字 (Detect Only)
        if mode == "detect_only":
            # 1. 预处理（给图片洗个澡，调整大小或灰度等）
            t_pre = time.perf_counter()
            det_img = run_detector_preprocess(image, self.config.preprocess_detector, save_ctx=save_ctx)
            pre_ms = round((time.perf_counter() - t_pre) * 1000, 2)
            out.stats["preprocess_ms"] = pre_ms
            out.stats["preprocess_detector_ms"] = pre_ms
            out.stats["preprocess_decoder_ms"] = 0.0
            
            # 2. 交给检测器（比如 YOLO）去找条码
            t_det = time.perf_counter()
            out.detections = self.detector.detect(det_img, context) # 找到所有的框
            yolo_ms = round((time.perf_counter() - t_det) * 1000, 2)
            
            # 3. 记录耗时
            out.stats["yolo_detect_ms"] = yolo_ms
            out.stats["zxing_detect_ms"] = 0.0
            out.stats["detect_ms"] = yolo_ms
            
        # 模式2：直接读文字，不找位置 (Decode Only)
        elif mode == "decode_only":
            # 1. 解码前的预处理
            t_pre = time.perf_counter()
            dec_img = run_decoder_preprocess(image, self.config.preprocess_decoder, save_ctx=save_ctx)
            pre_ms = round((time.perf_counter() - t_pre) * 1000, 2)
            out.stats["preprocess_ms"] = pre_ms
            out.stats["preprocess_detector_ms"] = 0.0
            out.stats["preprocess_decoder_ms"] = pre_ms
            
            # 2. 交给解码器（比如 ZXing）直接全图扫描读文字
            t_det = time.perf_counter()
            # 注意这里 rois=None，表示没有区域信息，就是全图扫
            out.decodes = self.decoder.decode(dec_img, rois=None, context=context)
            zxing_ms = round((time.perf_counter() - t_det) * 1000, 2)
            
            # 3. 记录耗时
            out.stats["yolo_detect_ms"] = 0.0
            out.stats["zxing_detect_ms"] = zxing_ms
            out.stats["detect_ms"] = zxing_ms
            
        # 模式3：既找位置，又读文字 (Detect and Decode - 最常用的完整模式)
        elif mode == "detect_decode":
            # 1. 为检测器做预处理
            t_pre_det = time.perf_counter()
            det_img = run_detector_preprocess(image, self.config.preprocess_detector, save_ctx=save_ctx)
            pre_det_ms = round((time.perf_counter() - t_pre_det) * 1000, 2)
            
            # 2. 交给检测器找位置 (AI 找框)
            t_yolo = time.perf_counter()
            dets = self.detector.detect(det_img, context)
            yolo_ms = round((time.perf_counter() - t_yolo) * 1000, 2)
            out.detections = dets # 把找到的框存下来
            
            # 3. 交给解码器读文字
            t_zxing = time.perf_counter()
            # 注意：这里把刚刚找到的框 (dets) 作为参数传给了解码器。
            # 解码器会把图片切成一个个小块，只去读这些小块里面的条码。
            out.decodes = self.decoder.decode(image, rois=dets, context=context)
            zxing_ms = round((time.perf_counter() - t_zxing) * 1000, 2)
            
            # 4. 记录各种耗时
            out.stats["preprocess_ms"] = pre_det_ms
            out.stats["preprocess_detector_ms"] = pre_det_ms
            # 这里写 0 是因为切图的预处理耗时算在 zxing 解码器里面了
            out.stats["preprocess_decoder_ms"] = 0.0
            out.stats["yolo_detect_ms"] = yolo_ms
            out.stats["zxing_detect_ms"] = zxing_ms
            out.stats["detect_ms"] = round(yolo_ms + zxing_ms, 2)
            
        else:
            # 如果配置写错了，报错提醒
            raise ValueError(f"不支持的 mode: {mode}")

        # 计算总耗时
        out.stats["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        
        # 把装满结果的盒子交出去
        return out
