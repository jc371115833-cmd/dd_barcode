import time
from typing import Any, Dict

from dd_barcode.config import AppConfig
from dd_barcode.preprocess import run_decoder_preprocess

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
        if config.task.mode in {"detect_only", "detect_decode"}:
            self.detector = detector_registry.build(config.detector.name, params=config.detector.params)
        # 根据配置，去注册中心(registry)里把指定的“解码器”造出来（比如 zxing）
        if config.task.mode in {"decode_only", "detect_decode"}:
            self.decoder = decoder_registry.build(config.decoder.name, params=config.decoder.params)

    def run(self, image: Any = None, save_ctx: Dict[str, Any] = None) -> RunOutput:
        """
        干活的主函数。外界调用这个函数来处理一张图片。
        
        Args:
            image: 输入的图片数据
                   - 类型: numpy.ndarray (通常由 OpenCV 的 cv2.imread 读取)
                   - 格式: BGR 通道顺序，shape 通常为 (H, W, 3) 的三维矩阵
                   - 如果传入 None，函数会直接返回空的 RunOutput。
            save_ctx: 保存中间调试图片的上下文参数字典（可选）
                   - 例如: {"save_preprocess_steps": True, "target_dir": "runs/predict", "file_name": "test.jpg"}
                   - 这些信息会传递给底层的预处理模块，方便把中间处理效果图存下来分析。
            
        Returns:
            RunOutput: 包含本次处理所有结果的数据盒子，主要包含：
                   - detections (List[Detection]): YOLO 找到的所有条码位置框（不管有没有读出文字）。
                   - decodes (List[DecodeResult]): ZXing 成功读出的条码内容及对应位置。
                   - stats (Dict[str, float]): 各个处理阶段的耗时统计（如 yolo_detect_ms, zxing_detect_ms 等）。
        """
        # 获取当前的工作模式
        mode = self.config.task.mode
        
        # 准备一个上下文信息，传给后面的工人（检测器、解码器）用
        context: Dict[str, Any] = {
            "pipeline": self.config.pipeline, # 是否启用了某些特殊的流水线优化
            "decoder_preprocess": self.config.preprocess_decoder,   # 解码前的图片处理规则
            "save_ctx": save_ctx, # 保存调试图的参数
        }
        
        # 准备一个空的输出盒子，后面用来装结果
        out = RunOutput()
        
        # 记录程序开始的时间（用来算耗时）
        t0 = time.perf_counter()

        # 模式1：只找位置，不读文字 (Detect Only)
        if mode == "detect_only":
            # 1. Detector 前预处理模块已移除，这里直接记为 0
            out.stats["preprocess_ms"] = 0.0
            out.stats["preprocess_decoder_ms"] = 0.0
            
            # 2. 交给检测器（比如 YOLO）去找条码
            t_det = time.perf_counter()
            out.detections = self.detector.detect(image, context) # 找到所有的框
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
            # 1. Detector 前预处理模块已移除，直接交给检测器找位置 (AI 找框)
            t_yolo = time.perf_counter()
            dets = self.detector.detect(image, context)
            yolo_ms = round((time.perf_counter() - t_yolo) * 1000, 2)
            out.detections = dets # 把找到的框存下来
            
            # 2. 交给解码器读文字
            t_zxing = time.perf_counter()
            # 注意：这里把刚刚找到的框 (dets) 作为参数传给了解码器。
            # 解码器会把图片切成一个个小块，只去读这些小块里面的条码。
            out.decodes = self.decoder.decode(image, rois=dets, context=context)
            zxing_ms = round((time.perf_counter() - t_zxing) * 1000, 2)
            
            # 3. 记录各种耗时
            out.stats["preprocess_ms"] = 0.0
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
