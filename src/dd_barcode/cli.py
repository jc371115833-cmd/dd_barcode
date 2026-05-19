"""命令行入口与运行模式分发。"""

import argparse
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dd_barcode.config import AppConfig, CameraConfig, load_camera_config, load_config
from dd_barcode.core import Orchestrator
from dd_barcode.core import decoder_registry, detector_registry
from dd_barcode.decoders.zxing_decoder import ZxingDecoder
from dd_barcode.decoders.wechat_decoder import WeChatDecoder
from dd_barcode.decoders.dmtx_decoder import DmtxDecoder
from dd_barcode.decoders.opencv_qr_decoder import OpenCVQrDecoder
from dd_barcode.decoders.zbar_decoder import ZbarDecoder
from dd_barcode.detectors.yolo_detector import YoloDetector
from dd_barcode.output import SummaryReporter, Visualizer
from dd_barcode.output.evaluator import DetectionEvaluator


def _register_builtin_plugins() -> None:
    """注册项目内置的检测器与解码器。"""

    detector_registry.register("yolo", lambda params=None: YoloDetector(params=params))
    decoder_registry.register("zxing", lambda params=None: ZxingDecoder(params=params))
    decoder_registry.register("wechat", lambda params=None: WeChatDecoder(params=params))
    decoder_registry.register("dmtx", lambda params=None: DmtxDecoder(params=params))
    decoder_registry.register("opencv_qr", lambda params=None: OpenCVQrDecoder(params=params))
    decoder_registry.register("zbar", lambda params=None: ZbarDecoder(params=params))


def _imread_unicode(image_path: str) -> np.ndarray:
    """读取可能包含中文路径的图像文件。

    Args:
        image_path: 图像路径。

    Returns:
        读取到的 BGR 图像。

    Raises:
        ValueError: 图像读取失败时抛出。
    """

    file_bytes = np.fromfile(os.fspath(image_path), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"图片读取失败: {image_path}")
    return img


def _iter_image_files(source: str) -> List[str]:
    """解析输入路径并返回待处理图像列表。

    Args:
        source: 单张图片路径或文件夹路径。

    Returns:
        按名称排序后的图像路径列表；当路径不存在或不包含有效图片时返回空列表。
    """

    p = Path(source)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        return [
            str(x)
            for x in sorted(p.iterdir())
            if x.is_file() and x.suffix.lower() in exts
        ]
    return []


def _to_row_items(decodes: List[Any], time_stats: Dict[str, float]) -> List[Dict[str, Any]]:
    """将解码结果转换为 CSV 友好的字典列表。

    Args:
        decodes: 解码结果列表。
        time_stats: 本次处理的耗时统计。

    Returns:
        CSV 行字典列表。若无解码结果，返回一行仅包含耗时信息的占位记录。
    """
    if not decodes:
        return [{"type": "", "data": "", "rect": "", "time_stats": dict(time_stats)}]

    rows: List[Dict[str, Any]] = []
    for item in decodes:
        rows.append(
            {
                "type": item.code_type,
                "data": item.text,
                "rect": list(item.bbox) if item.bbox else "",
                "time_stats": dict(time_stats),
            }
        )
    return rows


def _to_yolo_det_tuples(
    detections: List[Any],
) -> List[Tuple[int, int, int, int, float, int, str]]:
    """将内部检测结果转换为可视化和 CSV 使用的扁平元组。

    Args:
        detections: 检测结果列表。

    Returns:
        `(x1, y1, x2, y2, score, class_id, class_name)` 元组列表。
    """

    out: List[Tuple[int, int, int, int, float, int, str]] = []
    for d in detections:
        x, y, w, h = d.bbox
        x1, y1, x2, y2 = x, y, x + w, y + h
        conf = float(d.score or 0.0)
        cls_id = int(d.class_id) if d.class_id is not None else -1
        cls_name = str(d.class_name or "")
        out.append((x1, y1, x2, y2, conf, cls_id, cls_name))
    return out


def _update_fps_counter(shown_fps: float, fps_ema: Optional[float], last_fps_tick: float) -> Tuple[float, Optional[float], float]:
    """
    计算并平滑实时处理的帧率 (FPS)。
    
    采用指数移动平均 (EMA) 算法，避免 FPS 数值跳动太快导致看不清。
    
    Args:
        shown_fps: 上一次显示的 FPS 数值
        fps_ema: 当前的 EMA 累计值
        last_fps_tick: 上一帧处理完毕的时间戳
        
    Returns:
        (当前应该显示的平滑FPS, 新的EMA累计值, 当前时间戳)
    """
    now = time.perf_counter()
    delta = now - last_fps_tick
    if delta > 0:
        inst = 1.0 / delta # 当前这一帧的瞬时 FPS
        # 0.9 的历史权重 + 0.1 的新权重，让数值变化更平滑
        fps_ema = inst if fps_ema is None else (0.9 * fps_ema + 0.1 * inst)
        shown_fps = fps_ema
    return shown_fps, fps_ema, now


def _build_video_writer(video_path: str, frame_shape: Tuple[int, ...], fps: float, codec: str) -> Optional[cv2.VideoWriter]:
    """
    初始化 OpenCV 的视频写入器。
    
    Args:
        video_path: 保存视频的绝对路径
        frame_shape: 视频画面的尺寸 (通常通过 img.shape 获取)
        fps: 写入视频的帧率
        codec: 视频编码格式 (如 'mp4v')
        
    Returns:
        VideoWriter 实例。如果初始化失败（比如编码器不支持）则返回 None
    """
    h, w = frame_shape[:2]
    # 取 codec 的前四个字符作为 fourcc 码
    fourcc = cv2.VideoWriter_fourcc(*((codec or "mp4v")[:4]))
    writer = cv2.VideoWriter(video_path, fourcc, max(1.0, float(fps)), (w, h))
    if not writer.isOpened():
        return None
    return writer


def _draw_camera_overlay(
    vis_img: np.ndarray,
    camera_cfg: CameraConfig,
    mode_name: str,
    frame_idx: int,
    fps: float,
) -> np.ndarray:
    """
    在摄像头画面左上角绘制状态信息（OSD 叠加层）。
    
    Args:
        vis_img: 当前要显示的画面
        camera_cfg: 摄像头配置 (决定是否显示以及显示哪些内容)
        mode_name: 当前的工作模式 (如 detect_decode)
        frame_idx: 当前处理到的帧数
        fps: 当前的实时处理帧率
        
    Returns:
        绘制好文字信息的画面
    """
    if not camera_cfg.show_overlay:
        return vis_img
        
    lines: List[str] = []
    if camera_cfg.show_mode:
        lines.append(f"Mode: {mode_name}")
    if camera_cfg.show_fps:
        lines.append(f"FPS: {fps:.2f}")
    if camera_cfg.show_frame_index:
        lines.append(f"Frame: {frame_idx}")
        
    if not lines:
        return vis_img
        
    x, y = 10, 22   # 起始坐标
    line_h = 20     # 行高
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    for i, text in enumerate(lines):
        yy = y + i * line_h
        # 描边效果：先用粗的黑笔画底色，再用细的黄笔画内部，防止在白色背景下看不清文字
        cv2.putText(vis_img, text, (x + 1, yy + 1), font, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis_img, text, (x, yy), font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return vis_img

def _image_prefetch_worker(files: List[str], q: "queue.Queue"):
    """后台图片预读线程。

    Args:
        files: 待处理图片路径列表。
        q: 生产者写入、消费者读取的队列。

    Returns:
        None。

    Raises:
        无。单张图片读取失败时仅打印日志并跳过。
    """

    for idx, fp in enumerate(files, 1):
        t0 = time.perf_counter()
        try:
            img = _imread_unicode(fp)
        except Exception as e:
            print(f"读取图片失败跳过: {fp}, {e}")
            continue
        read_ms = round((time.perf_counter() - t0) * 1000, 2)
        q.put((idx, fp, img, read_ms))
    q.put(None)


def _camera_prefetch_worker(
    cap: cv2.VideoCapture,
    q: "queue.Queue",
    camera_cfg: CameraConfig,
    stop_event: threading.Event,
) -> None:
    """后台摄像头预读线程。

    Args:
        cap: 已打开的摄像头对象。
        q: 生产者写入、消费者读取的队列。
        camera_cfg: 摄像头配置。
        stop_event: 停止信号。

    Returns:
        None。
    """

    frame_interval = (
        (1.0 / float(camera_cfg.target_fps))
        if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0
        else 0.0
    )
    next_frame_ts = time.perf_counter()
    frame_idx = 0
    
    while not stop_event.is_set():
        if frame_interval > 0:
            now = time.perf_counter()
            if now < next_frame_ts:
                time.sleep(next_frame_ts - now)
            next_frame_ts = max(next_frame_ts + frame_interval, time.perf_counter())

        t0 = time.perf_counter()
        ok, frame = cap.read()
        read_ms = round((time.perf_counter() - t0) * 1000, 2)

        if not ok:
            break

        frame_idx += 1
        try:
            while not stop_event.is_set():
                try:
                    q.put((frame_idx, frame, read_ms), timeout=0.1)
                    break
                except queue.Full:
                    continue
        except Exception:
            break
    q.put(None)  # 结束标志


def _write_summary(
    cfg: AppConfig,
    summary: SummaryReporter,
    target_dir: Optional[str],
    source: str,
    show_value: bool,
    total_input_images: Optional[int] = None,
    eval_results: Dict[str, float] = None,
) -> None:
    """根据运行结果生成 summary 文本报告。

    Args:
        cfg: 主配置。
        summary: 汇总写出器。
        target_dir: 结果输出目录。
        source: 输入源描述。
        show_value: 是否显示结果窗口。
        total_input_images: 总输入图片数，可选。

    Returns:
        None。
    """

    if not (
        cfg.output.save
        and cfg.output.save_csv
        and cfg.output.save_summary
        and target_dir
    ):
        return

    if cfg.task.mode == "detect_only":
        summary.write_detect_only_summary_from_yolo_csv(
            target_dir=target_dir,
            source=source,
            save=cfg.output.save,
            show=show_value,
            verbose=cfg.output.verbose,
            total_input_images=total_input_images,
            eval_results=eval_results,
            decoder_name=cfg.decoder.name,
            decoder_router_enabled=bool(cfg.pipeline.decoder_router.enabled),
            default_decoder_name=str(cfg.pipeline.decoder_router.default_decoder or ""),
        )
    else:
        summary.write_from_csv(
            target_dir=target_dir,
            source=source,
            save=cfg.output.save,
            show=show_value,
            verbose=cfg.output.verbose,
            eval_results=eval_results,
            decoder_name=cfg.decoder.name,
            decoder_router_enabled=bool(cfg.pipeline.decoder_router.enabled),
            default_decoder_name=str(cfg.pipeline.decoder_router.default_decoder or ""),
        )


def _run_image_mode(
    cfg: AppConfig,
    orchestrator: Orchestrator,
    visualizer: Visualizer,
    summary: SummaryReporter,
) -> Dict[str, Any]:
    """执行图片/文件夹模式。

    Args:
        cfg: 主配置。
        orchestrator: 核心编排器。
        visualizer: 结果可视化器。
        summary: 汇总写出器。

    Returns:
        图片模式运行统计字典。

    Raises:
        FileNotFoundError: 输入路径不存在或不包含可处理图片时抛出。
    """

    files = _iter_image_files(cfg.task.source)
    if not files:
        raise FileNotFoundError(f"未找到可处理输入: {cfg.task.source}")

    target_dir = visualizer.get_save_dir() if cfg.output.save else None
    all_decode_count = 0
    all_detect_count = 0

    evaluator = None
    if cfg.output.evaluate_yolo and target_dir:
        evaluator = DetectionEvaluator(save_dir=target_dir)

    total_files = len(files)
    queue_size = cfg.task.image_prefetch_queue_size
    if queue_size > 0:
        q = queue.Queue(maxsize=queue_size)
        prefetch_thread = threading.Thread(
            target=_image_prefetch_worker,
            args=(files, q),
            daemon=True,
        )
        prefetch_thread.start()
        def get_next_item():
            t0 = time.perf_counter()
            item = q.get()
            wait_ms = round((time.perf_counter() - t0) * 1000, 2)
            if item is None:
                return None
            return item + (wait_ms,)
    else:
        file_iter = enumerate(files, 1)
        def get_next_item():
            try:
                idx, fp = next(file_iter)
                t0 = time.perf_counter()
                try:
                    img = _imread_unicode(fp)
                except Exception as e:
                    print(f"读取图片失败跳过: {fp}, {e}")
                    return get_next_item()
                read_ms = round((time.perf_counter() - t0) * 1000, 2)
                # 单线程下，等待时间就是读取时间
                return (idx, fp, img, read_ms, read_ms)
            except StopIteration:
                return None

    while True:
        item = get_next_item()
        if item is None:
            break
        idx, fp, img, read_ms, wait_ms = item

        save_ctx = {
            "save_preprocess_steps": cfg.output.save_preprocess_steps and bool(target_dir),
            "target_dir": target_dir,
            "file_name": Path(fp).name,
        }
        out = orchestrator.run(image=img, save_ctx=save_ctx)
        stats = dict(out.stats)
        stats["read_img_ms"] = read_ms
        stats["wait_img_ms"] = wait_ms
        # 实际耗时 = 等待时间 + 推理时间
        stats["total_ms"] = round(wait_ms + stats.get("total_ms", 0.0), 2)

        rows = _to_row_items(out.decodes, stats)
        yolo_dets = _to_yolo_det_tuples(out.detections)
        all_detect_count += len(yolo_dets)
        all_decode_count += sum(1 for r in rows if r.get("data"))

        if evaluator is not None:
            evaluator.add_image_result(fp, out.detections, img.shape[:2])

        detect_success = len(yolo_dets) > 0
        decode_success = any(bool(r.get("data")) for r in rows)
        detect_text = "N/A"
        decode_text = "N/A"
        if cfg.task.mode in {"detect_only", "detect_decode"}:
            detect_text = "成功" if detect_success else "失败"
        if cfg.task.mode in {"decode_only", "detect_decode"}:
            decode_text = "成功" if decode_success else "失败"
        if cfg.output.verbose:
            print(
                f"[{idx}/{total_files}] {Path(fp).name} | 定位: {detect_text} | 解码: {decode_text}"
            )

        vis_img = img.copy()
        if cfg.task.mode in {"detect_only", "detect_decode"} and yolo_dets:
            vis_img = visualizer.draw_yolo_detections(vis_img, yolo_dets)
        if cfg.task.mode in {"decode_only", "detect_decode"}:
            vis_img = visualizer.draw(vis_img, out.decodes)
        if cfg.output.show:
            cv2.imshow("Barcode Result", vis_img)
            cv2.waitKey(1)
        if cfg.output.save and target_dir:
            if cfg.output.save_visualization:
                visualizer.save_image(vis_img, fp, target_dir)
            if cfg.output.save_csv and cfg.task.mode in {"decode_only", "detect_decode"}:
                visualizer.save_csv(rows, fp, target_dir)
            if cfg.output.save_csv and cfg.task.mode in {"detect_only", "detect_decode"}:
                visualizer.save_yolo_csv(yolo_dets, fp, target_dir, time_stats=stats)

    if queue_size > 0:
        prefetch_thread.join(timeout=1.0)

    if cfg.output.show:
        cv2.destroyAllWindows()
        
    eval_results = evaluator.evaluate() if evaluator else None
    
    _write_summary(
        cfg=cfg,
        summary=summary,
        target_dir=target_dir,
        source=cfg.task.source,
        show_value=cfg.output.show,
        eval_results=eval_results,
    )
    return {
        "mode": cfg.task.mode,
        "images": len(files),
        "detections": all_detect_count,
        "decodes": all_decode_count,
        "save_dir": target_dir,
        "camera": False,
    }


def _run_camera_mode(
    cfg: AppConfig,
    camera_cfg: CameraConfig,
    orchestrator: Orchestrator,
    visualizer: Visualizer,
    summary: SummaryReporter,
) -> Dict[str, Any]:
    """执行摄像头模式。

    Args:
        cfg: 主配置。
        camera_cfg: 摄像头配置。
        orchestrator: 核心编排器。
        visualizer: 结果可视化器。
        summary: 汇总写出器。

    Returns:
        摄像头模式运行统计字典。

    Raises:
        RuntimeError: 摄像头无法打开时抛出。
    """

    if isinstance(camera_cfg.camera_index, str) and not str(camera_cfg.camera_index).isdigit():
        cap = cv2.VideoCapture(camera_cfg.camera_index, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(int(camera_cfg.camera_index))

    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {camera_cfg.camera_index}")
    if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0:
        cap.set(cv2.CAP_PROP_FPS, float(camera_cfg.target_fps))

    target_dir = visualizer.get_save_dir() if cfg.output.save else None
    frame_idx = 0
    all_detect_count = 0
    all_decode_count = 0
    quit_ord = ord((camera_cfg.quit_key or "q")[0])

    shown_fps = 0.0
    fps_ema = None
    last_fps_tick = time.perf_counter()
    video_writer: Optional[cv2.VideoWriter] = None
    show_window = bool(cfg.output.show)

    queue_size = cfg.task.camera_prefetch_queue_size
    if queue_size > 0:
        q = queue.Queue(maxsize=queue_size)
        stop_event = threading.Event()
        prefetch_thread = threading.Thread(
            target=_camera_prefetch_worker,
            args=(cap, q, camera_cfg, stop_event),
            daemon=True,
        )
        prefetch_thread.start()
        def get_next_frame():
            t0 = time.perf_counter()
            item = q.get()
            wait_ms = round((time.perf_counter() - t0) * 1000, 2)
            if item is None:
                return None
            return item + (wait_ms,)
    else:
        frame_interval = (
            (1.0 / float(camera_cfg.target_fps))
            if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0
            else 0.0
        )
        next_frame_ts = time.perf_counter()
        frame_counter = [0]
        stop_event = threading.Event()
        
        def get_next_frame():
            if frame_interval > 0:
                now = time.perf_counter()
                nonlocal next_frame_ts
                if now < next_frame_ts:
                    time.sleep(next_frame_ts - now)
                next_frame_ts = max(next_frame_ts + frame_interval, time.perf_counter())

            t0 = time.perf_counter()
            ok, frame = cap.read()
            read_ms = round((time.perf_counter() - t0) * 1000, 2)
            
            if not ok:
                return None
                
            frame_counter[0] += 1
            # 单线程下，等待时间就是读取时间
            return (frame_counter[0], frame, read_ms, read_ms)

    try:
        while True:
            item = get_next_frame()
            if item is None:
                break
            frame_idx, frame, read_ms, wait_ms = item
            safe_cam_id = str(camera_cfg.camera_index).split()[0] if isinstance(camera_cfg.camera_index, str) else camera_cfg.camera_index
            frame_name = f"camera_{safe_cam_id}_frame_{frame_idx:06d}.jpg"

            save_ctx = {
                "save_preprocess_steps": cfg.output.save_preprocess_steps and bool(target_dir),
                "target_dir": target_dir,
                "file_name": frame_name,
            }
            out = orchestrator.run(image=frame, save_ctx=save_ctx)

            stats = dict(out.stats)
            stats["read_img_ms"] = read_ms
            stats["wait_img_ms"] = wait_ms
            stats["total_ms"] = round(wait_ms + stats.get("total_ms", 0.0), 2)
            rows = _to_row_items(out.decodes, stats)
            yolo_dets = _to_yolo_det_tuples(out.detections)
            all_detect_count += len(yolo_dets)
            all_decode_count += sum(1 for r in rows if r.get("data"))

            vis_img = frame.copy()
            if cfg.task.mode in {"detect_only", "detect_decode"} and yolo_dets:
                vis_img = visualizer.draw_yolo_detections(vis_img, yolo_dets)
            if cfg.task.mode in {"decode_only", "detect_decode"}:
                vis_img = visualizer.draw(vis_img, out.decodes)

            shown_fps, fps_ema, last_fps_tick = _update_fps_counter(shown_fps, fps_ema, last_fps_tick)
            vis_img = _draw_camera_overlay(
                vis_img=vis_img,
                camera_cfg=camera_cfg,
                mode_name=cfg.task.mode,
                frame_idx=frame_idx,
                fps=shown_fps,
            )

            if show_window:
                cv2.imshow(camera_cfg.window_title, vis_img)
                if cv2.waitKey(1) & 0xFF == quit_ord:
                    stop_event.set()
                    break

            if cfg.output.save and target_dir:
                if camera_cfg.save_video:
                    if video_writer is None:
                        safe_cam_id = str(camera_cfg.camera_index).split()[0] if isinstance(camera_cfg.camera_index, str) else camera_cfg.camera_index
                        default_video_name = f"camera_{safe_cam_id}_{cfg.task.mode}.mp4"
                        video_name = camera_cfg.video_name or default_video_name
                        video_path = os.path.join(target_dir, video_name)
                        write_fps = (
                            float(camera_cfg.video_fps)
                            if camera_cfg.video_fps and float(camera_cfg.video_fps) > 0
                            else float(camera_cfg.target_fps or 20.0)
                        )
                        video_writer = _build_video_writer(
                            video_path=video_path,
                            frame_shape=vis_img.shape,
                            fps=write_fps,
                            codec=camera_cfg.video_codec,
                        )
                    if video_writer is not None:
                        video_writer.write(vis_img)
                elif camera_cfg.save_frames:
                    if cfg.output.save_visualization:
                        visualizer.save_image(vis_img, frame_name, target_dir)

                if cfg.output.save_csv and cfg.task.mode in {"decode_only", "detect_decode"}:
                    visualizer.save_csv(rows, frame_name, target_dir)
                if cfg.output.save_csv and cfg.task.mode in {"detect_only", "detect_decode"}:
                    visualizer.save_yolo_csv(yolo_dets, frame_name, target_dir, time_stats=stats)

            if camera_cfg.max_frames is not None and frame_idx >= int(camera_cfg.max_frames):
                stop_event.set()
                break
    finally:
        stop_event.set()
        if queue_size > 0:
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            prefetch_thread.join(timeout=1.0)
            
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if show_window:
            cv2.destroyAllWindows()

    _write_summary(
        cfg=cfg,
        summary=summary,
        target_dir=target_dir,
        source=f"camera:{camera_cfg.camera_index}",
        show_value=show_window,
        total_input_images=frame_idx,
        eval_results=None,
    )
    return {
        "mode": cfg.task.mode,
        "images": frame_idx,
        "detections": all_detect_count,
        "decodes": all_decode_count,
        "save_dir": target_dir,
        "camera": True,
        "camera_index": camera_cfg.camera_index,
    }


def main() -> None:
    """命令行主入口。

    Returns:
        None。
    """

    default_config_path = str(Path(__file__).parent / "config/default_configs/config.yaml")
    parser = argparse.ArgumentParser(description="DD-Barcode command line interface")
    parser.add_argument("--config", type=str, default=default_config_path, help="配置文件路径")
    args = parser.parse_args()

    _register_builtin_plugins()

    cfg = load_config(args.config)
    orchestrator = Orchestrator(cfg)
    visualizer = Visualizer(draw_text=True, save_dir=cfg.output.save_dir)
    summary = SummaryReporter()

    if cfg.task.source == "camera":
        camera_cfg = load_camera_config(cfg.task.camera_config_path)
        run_stats = _run_camera_mode(cfg, camera_cfg, orchestrator, visualizer, summary)
    else:
        run_stats = _run_image_mode(cfg, orchestrator, visualizer, summary)

    print(
        json.dumps(
            run_stats,
            ensure_ascii=False,
            indent=2,
        )
    )

if __name__ == "__main__":
    main()
