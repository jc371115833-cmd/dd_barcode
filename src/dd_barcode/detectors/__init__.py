"""
detectors 包
================================================================================
封装各种目标检测模型，负责在图像中定位条码/二维码的位置（画框），
但不负责读取条码内的内容。

功能概述:
    - YoloDetector: 基于 Ultralytics YOLO 的目标检测器实现
    - 通过 model.cache 缓存已加载的模型权重，避免重复加载
    - 支持通过 conf_thres / iou_thres 调节检测灵敏度
    - 支持 CPU / CUDA 设备指定

对外接口:
    YoloDetector
        detect(image, context) -> List[Detection]
            对给定图像执行检测，返回检测结果列表
================================================================================
"""

from .yolo_detector import YoloDetector

__all__ = ["YoloDetector"]
