
import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dd_barcode.config.loader import load_camera_config, load_config
from dd_barcode.config.schema import AppConfig, CameraConfig
from dd_barcode.core.orchestrator import Orchestrator
from dd_barcode.core.registry import decoder_registry, detector_registry
from dd_barcode.decoders.zxing_decoder import ZxingDecoder
from dd_barcode.detectors.yolo_detector import YoloDetector
from dd_barcode.output import SummaryReporter, Visualizer


def _register_builtin_plugins() -> None:
    """
    注册系统内置的检测器和解码器插件。
    将 YOLO 和 ZXing 默认注册至 registry。
    """
    detector_registry.register("yolo", lambda params=None: YoloDetector(params=params))
    decoder_registry.register("zxing", lambda params=None: ZxingDecoder(params=params))


def _imread_unicode(image_path: str) -> np.ndarray:
    """
    使用 OpenCV 读取可能包含中文路径的图像文件。
    
    Args:
        image_path: 图像路径
        
    Returns:
        numpy.ndarray: 读取的图像数据 (BGR 格式)
    """
    file_bytes = np.fromfile(os.fspath(image_path), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"图片读取失败: {image_path}")
    return img


def _iter_image_files(source: str) -> List[str]:
    p = Path(source)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        return [str(x) for x in sorted(p.iterdir()) if x.is_file() and x.suffix.lower() in exts]
    return []


def _to_row_items(decodes: List[Any], time_stats: Dict[str, float]) -> List[Dict[str, Any]]:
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


def _to_yolo_det_tuples(detections: List[Any]) -> List[Tuple[int, int, int, int, float, int, str]]:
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
    now = time.perf_counter()
    delta = now - last_fps_tick
    if delta > 0:
        inst = 1.0 / delta
        fps_ema = inst if fps_ema is None else (0.9 * fps_ema + 0.1 * inst)
        shown_fps = fps_ema
    return shown_fps, fps_ema, now


def _build_video_writer(video_path: str, frame_shape: Tuple[int, ...], fps: float, codec: str) -> Optional[cv2.VideoWriter]:
    h, w = frame_shape[:2]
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
    if not camera_cfg.display.show_overlay:
        return vis_img
    lines: List[str] = []
    if camera_cfg.display.show_mode:
        lines.append(f"Mode: {mode_name}")
    if camera_cfg.display.show_fps:
        lines.append(f"FPS: {fps:.2f}")
    if camera_cfg.display.show_frame_index:
        lines.append(f"Frame: {frame_idx}")
    if not lines:
        return vis_img
    x, y = 10, 22
    line_h = 20
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, text in enumerate(lines):
        yy = y + i * line_h
        cv2.putText(vis_img, text, (x + 1, yy + 1), font, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis_img, text, (x, yy), font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return vis_img


def _write_summary(
    cfg: AppConfig,
    summary: SummaryReporter,
    target_dir: Optional[str],
    source: str,
    show_value: bool,
    total_input_images: Optional[int] = None,
) -> None:
    if not (cfg.output.save and cfg.output.save_csv and cfg.output.save_summary and target_dir):
        return
    if cfg.mode == "detect_only":
        summary.write_detect_only_summary_from_yolo_csv(
            target_dir=target_dir,
            source=source,
            save=cfg.output.save,
            show=show_value,
            verbose=cfg.runtime.verbose,
            total_input_images=total_input_images,
        )
    else:
        summary.write_from_csv(
            target_dir=target_dir,
            source=source,
            save=cfg.output.save,
            show=show_value,
            verbose=cfg.runtime.verbose,
        )


def _run_image_mode(
    cfg: AppConfig,
    orchestrator: Orchestrator,
    visualizer: Visualizer,
    summary: SummaryReporter,
) -> Dict[str, Any]:
    files = _iter_image_files(cfg.input.source)
    if not files:
        raise FileNotFoundError(f"未找到可处理输入: {cfg.input.source}")
    target_dir = visualizer.get_save_dir() if cfg.output.save else None
    all_decode_count = 0
    all_detect_count = 0

    total_files = len(files)
    for idx, fp in enumerate(files, 1):
        t0 = time.perf_counter()
        img = _imread_unicode(fp)
        read_ms = round((time.perf_counter() - t0) * 1000, 2)

        save_ctx = {
            "save_preprocess_steps": cfg.output.save_preprocess_steps and bool(target_dir),
            "target_dir": target_dir,
            "file_name": Path(fp).name
        }
        out = orchestrator.run(image=img, save_ctx=save_ctx)
        stats = dict(out.stats)
        stats["read_img_ms"] = read_ms
        stats["total_ms"] = round(read_ms + stats.get("total_ms", 0.0), 2)

        rows = _to_row_items(out.decodes, stats)
        yolo_dets = _to_yolo_det_tuples(out.detections)
        all_detect_count += len(yolo_dets)
        all_decode_count += len([r for r in rows if r.get("data")])

        detect_success = len(yolo_dets) > 0
        decode_success = any(bool(r.get("data")) for r in rows)
        detect_text = "N/A"
        decode_text = "N/A"
        if cfg.mode in {"detect_only", "detect_decode"}:
            detect_text = "成功" if detect_success else "失败"
        if cfg.mode in {"decode_only", "detect_decode"}:
            decode_text = "成功" if decode_success else "失败"
        if cfg.runtime.verbose:
            print(
                f"[{idx}/{total_files}] {Path(fp).name} | 定位: {detect_text} | 解码: {decode_text}"
            )

        vis_img = img.copy()
        if cfg.mode in {"detect_only", "detect_decode"} and yolo_dets:
            vis_img = visualizer.draw_yolo_detections(vis_img, yolo_dets)
        if cfg.mode in {"decode_only", "detect_decode"}:
            vis_img = visualizer.draw(vis_img, out.decodes)
        if cfg.output.show:
            cv2.imshow("Barcode Result", vis_img)
            cv2.waitKey(1)
        if cfg.output.save and target_dir:
            visualizer.save_image(vis_img, fp, target_dir)
            if cfg.output.save_csv and cfg.mode in {"decode_only", "detect_decode"}:
                visualizer.save_csv(rows, fp, target_dir)
            if cfg.output.save_csv and cfg.mode in {"detect_only", "detect_decode"}:
                visualizer.save_yolo_csv(yolo_dets, fp, target_dir, time_stats=stats)

    if cfg.output.show:
        cv2.destroyAllWindows()
    _write_summary(cfg=cfg, summary=summary, target_dir=target_dir, source=cfg.input.source, show_value=cfg.output.show)
    return {
        "mode": cfg.mode,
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
    cap = cv2.VideoCapture(int(camera_cfg.camera_index))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {camera_cfg.camera_index}")
    if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0:
        cap.set(cv2.CAP_PROP_FPS, float(camera_cfg.target_fps))

    target_dir = visualizer.get_save_dir() if cfg.output.save else None
    frame_idx = 0
    all_detect_count = 0
    all_decode_count = 0
    quit_ord = ord((camera_cfg.display.quit_key or "q")[0])
    frame_interval = (
        (1.0 / float(camera_cfg.target_fps))
        if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0
        else 0.0
    )
    next_frame_ts = time.perf_counter()
    shown_fps = 0.0
    fps_ema = None
    last_fps_tick = time.perf_counter()
    video_writer: Optional[cv2.VideoWriter] = None
    show_window = bool(camera_cfg.display.show_window)

    try:
        while True:
            if frame_interval > 0:
                now = time.perf_counter()
                if now < next_frame_ts:
                    time.sleep(next_frame_ts - now)
                next_frame_ts = max(next_frame_ts + frame_interval, time.perf_counter())

            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            frame_name = f"camera_{camera_cfg.camera_index}_frame_{frame_idx:06d}.jpg"

            save_ctx = {
                "save_preprocess_steps": cfg.output.save_preprocess_steps and bool(target_dir),
                "target_dir": target_dir,
                "file_name": frame_name
            }
            out = orchestrator.run(image=frame, save_ctx=save_ctx)
            stats = dict(out.stats)
            stats["read_img_ms"] = 0.0
            rows = _to_row_items(out.decodes, stats)
            yolo_dets = _to_yolo_det_tuples(out.detections)
            all_detect_count += len(yolo_dets)
            all_decode_count += len([r for r in rows if r.get("data")])

            vis_img = frame.copy()
            if cfg.mode in {"detect_only", "detect_decode"} and yolo_dets:
                vis_img = visualizer.draw_yolo_detections(vis_img, yolo_dets)
            if cfg.mode in {"decode_only", "detect_decode"}:
                vis_img = visualizer.draw(vis_img, out.decodes)
            shown_fps, fps_ema, last_fps_tick = _update_fps_counter(shown_fps, fps_ema, last_fps_tick)
            vis_img = _draw_camera_overlay(
                vis_img=vis_img,
                camera_cfg=camera_cfg,
                mode_name=cfg.mode,
                frame_idx=frame_idx,
                fps=shown_fps,
            )

            if show_window:
                cv2.imshow(camera_cfg.display.window_title, vis_img)
                if cv2.waitKey(1) & 0xFF == quit_ord:
                    break

            if cfg.output.save and target_dir:
                if camera_cfg.output.save_video:
                    if video_writer is None:
                        default_video_name = f"camera_{camera_cfg.camera_index}_{cfg.mode}.mp4"
                        video_name = camera_cfg.output.video_name or default_video_name
                        video_path = os.path.join(target_dir, video_name)
                        write_fps = (
                            float(camera_cfg.output.video_fps)
                            if camera_cfg.output.video_fps and float(camera_cfg.output.video_fps) > 0
                            else float(camera_cfg.target_fps or 20.0)
                        )
                        video_writer = _build_video_writer(
                            video_path=video_path,
                            frame_shape=vis_img.shape,
                            fps=write_fps,
                            codec=camera_cfg.output.video_codec,
                        )
                    if video_writer is not None:
                        video_writer.write(vis_img)
                elif camera_cfg.output.save_frames:
                    visualizer.save_image(vis_img, frame_name, target_dir)

                if cfg.output.save_csv and cfg.mode in {"decode_only", "detect_decode"}:
                    visualizer.save_csv(rows, frame_name, target_dir)
                if cfg.output.save_csv and cfg.mode in {"detect_only", "detect_decode"}:
                    visualizer.save_yolo_csv(yolo_dets, frame_name, target_dir, time_stats=stats)

            if camera_cfg.max_frames is not None and frame_idx >= int(camera_cfg.max_frames):
                break
    finally:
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
    )
    return {
        "mode": cfg.mode,
        "images": frame_idx,
        "detections": all_detect_count,
        "decodes": all_decode_count,
        "save_dir": target_dir,
        "camera": True,
        "camera_index": int(camera_cfg.camera_index),
    }


def main() -> None:
    """
    项目命令行主入口点。
    负责解析命令行参数、加载配置文件、初始化注册表、并根据配置分发至对应的执行模式 (图片/文件夹或摄像头)。
    """
    parser = argparse.ArgumentParser(description="modular detect/decode pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    _register_builtin_plugins()
    cfg = load_config(args.config)
    orchestrator = Orchestrator(cfg)
    visualizer = Visualizer(draw_text=True, save_dir=cfg.output.save_dir)
    summary = SummaryReporter()
    if cfg.camera.enabled:
        camera_cfg = load_camera_config(cfg.camera.config_path)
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
