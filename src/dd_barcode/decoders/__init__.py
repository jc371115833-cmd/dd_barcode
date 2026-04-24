"""
decoders 包
================================================================================
封装各种条码/二维码解码器，负责将图像中的黑白矩阵转换为人类可读的文本字符串。

功能概述:
    - ZxingDecoder: 基于 zxing-cpp (ZXing C++) 的高性能解码器实现
    - 支持 detect_decode 模式下的 ROI (Region of Interest) 局部解码
    - 支持多尺度 (multi_scale) 缩放尝试，提升模糊图片的解码成功率
    - 支持全图盲扫 (decode_only 模式)

对外接口:
    ZxingDecoder
        decode(image, rois, context) -> List[DecodeResult]
            对给定图像执行解码，返回解码结果列表
================================================================================
"""

from .zxing_decoder import ZxingDecoder

__all__ = ["ZxingDecoder"]
