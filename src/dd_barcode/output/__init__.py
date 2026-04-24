"""
output 包
================================================================================
负责处理结果的最终展示与持久化，包括图像绘制、CSV 报表生成和统计摘要。

功能概述:
    - Visualizer: 基于 OpenCV 的图像绘制工具，将检测框和解码结果绘制到图片上
    - SummaryReporter: 读取批量处理产生的 CSV 文件，生成统计摘要 (summary.txt)

对外接口:
    Visualizer
        draw(image, items)              -> 绘制解码结果框到图像上
        draw_yolo_detections(...)        -> 绘制 YOLO 检测框到图像上
        save_csv(rows, ...)             -> 追加写入 result.csv
        save_yolo_csv(detections, ...)  -> 追加写入 yolo_detections.csv
        get_save_dir()                  -> 获取或创建保存目录

    SummaryReporter
        write_from_csv(...)             -> 从 result.csv 生成 summary.txt 统计报表
        write_detect_only_summary_from_yolo_csv(...) -> 从 yolo_detections.csv 生成检测统计报表
================================================================================
"""

from .summary import SummaryReporter
from .visualizer import Visualizer

__all__ = ["Visualizer", "SummaryReporter"]
