"""
preprocess 包
================================================================================
负责图像在送入 AI 检测器或解码器之前的"清洗"工作，包含多种可组合的预处理步骤。

功能概述:
    - 灰度化 (grayscale)
    - 对比度增强 (CLAHE)
    - 去噪 (gaussian / median)
    - 二值化 (otsu / adaptive)
    - 形态学操作 (open / close)
    - 倾斜校正 (deskew)
    - 每一步处理均可独立开启/关闭，并支持保存中间步骤图用于调试

对外接口:
    run_detector_preprocess(image, cfg, save_ctx)
        -> 执行 YOLO 检测前的预处理流水线

    run_decoder_preprocess(image, cfg, save_ctx)
        -> 执行 ZXing 解码前（全图或 ROI 局部）的预处理流水线

    preprocess_grayscale(image, enabled)
    preprocess_enhance_contrast(image, enabled, clip_limit, tile_grid_size)
    preprocess_denoise(image, method, gaussian_kernel_size, median_kernel_size)
    preprocess_binarize(image, method, adaptive_block_size, adaptive_c)
    preprocess_morphology(image, method, kernel_size)
    preprocess_deskew(image, enabled)
        -> 各预处理步骤的独立函数，可单独调用
================================================================================
"""

from .stages import (
    preprocess_binarize,
    preprocess_denoise,
    preprocess_deskew,
    preprocess_enhance_contrast,
    preprocess_grayscale,
    preprocess_morphology,
    run_decoder_preprocess,
    run_detector_preprocess,
)

__all__ = [
    "preprocess_grayscale",
    "preprocess_enhance_contrast",
    "preprocess_denoise",
    "preprocess_binarize",
    "preprocess_morphology",
    "preprocess_deskew",
    "run_detector_preprocess",
    "run_decoder_preprocess",
]
