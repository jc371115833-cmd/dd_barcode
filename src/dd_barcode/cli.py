
import argparse
import json
import os
import time
import queue
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dd_barcode.config import AppConfig, CameraConfig, load_camera_config, load_config
from dd_barcode.core import Orchestrator
from dd_barcode.core import decoder_registry, detector_registry
from dd_barcode.decoders import ZxingDecoder
from dd_barcode.detectors import YoloDetector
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
    """
    解析用户输入的路径，找出所有需要处理的图片文件。
    
    支持两种输入：
    1. 如果输入的是一个具体的文件 (例如 test.jpg)，就只返回这一个文件。
    2. 如果输入的是一个文件夹 (例如 my_images/)，就扫描该文件夹，
       把里面所有的常见格式图片全部找出来，并按名字排好序返回。
       
    Args:
        source: 图片路径或文件夹路径
        
    Returns:
        包含所有找到的图片绝对/相对路径的列表
    """
    p = Path(source)
    if p.is_file():
        # 用户传的是单个文件，直接返回
        return [str(p)]
    if p.is_dir():
        # 用户传的是文件夹，过滤出常见的图片后缀，并且按文件名排序
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        return [str(x) for x in sorted(p.iterdir()) if x.is_file() and x.suffix.lower() in exts]
    
    # 既不是文件也不是文件夹，或者路径不存在，返回空列表
    return []


def _to_row_items(decodes: List[Any], time_stats: Dict[str, float]) -> List[Dict[str, Any]]:
    """
    将解码结果对象（DecodeResult）转换为准备写入 CSV 的字典数据。
    
    为了方便后续使用 Pandas 或者 csv 库保存为表格，需要把对象拆解成平铺的字典格式。
    
    Args:
        decodes: 包含多个 DecodeResult 对象的列表 (可能为空，代表没扫出码)
        time_stats: 本次处理过程中的各项耗时统计
        
    Returns:
        一个包含字典的列表，每个字典代表 CSV 中的一行。
        如果没有解码结果，会返回一行带有耗时数据但内容为空的占位数据。
    """
    if not decodes:
        # 如果没有扫出任何码，也需要返回一行数据，用于记录本次运行的耗时信息
        return [{"type": "", "data": "", "rect": "", "time_stats": dict(time_stats)}]
        
    rows: List[Dict[str, Any]] = []
    for item in decodes:
        rows.append(
            {
                "type": item.code_type,       # 条码的类型 (比如 QRCODE)
                "data": item.text,            # 解码出的文本内容
                "rect": list(item.bbox) if item.bbox else "", # 条码所在的坐标框
                "time_stats": dict(time_stats), # 各个阶段的处理耗时
            }
        )
    return rows


def _to_yolo_det_tuples(detections: List[Any]) -> List[Tuple[int, int, int, int, float, int, str]]:
    """
    将系统内部的 Detection 对象列表转换为画图/保存 CSV 需要的扁平化元组列表。
    
    因为 Detection 里的 bbox 是 (左上角x, 左上角y, 宽度, 高度) 格式 (x, y, w, h)，
    而后续画框和计算通常需要 (左上角x, 左上角y, 右下角x, 右下角y) 格式 (x1, y1, x2, y2)。
    
    Args:
        detections: 包含多个 Detection 对象的列表
        
    Returns:
        一个列表，每个元素是一个元组：(x1, y1, x2, y2, 置信度, 类别ID, 类别名称)
    """
    out: List[Tuple[int, int, int, int, float, int, str]] = []
    for d in detections:
        # 1. 解析原始坐标
        x, y, w, h = d.bbox
        # 2. 转换为 x1, y1, x2, y2 (左上角和右下角坐标)
        x1, y1, x2, y2 = x, y, x + w, y + h
        # 3. 解析其他属性，并处理可能为空的情况
        conf = float(d.score or 0.0)
        cls_id = int(d.class_id) if d.class_id is not None else -1
        cls_name = str(d.class_name or "")
        # 4. 打包成元组并添加到输出列表中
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
    """
    后台读图线程：专门负责从硬盘读图，然后塞进队列中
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
    q.put(None)  # 结束标志


def _camera_prefetch_worker(cap: cv2.VideoCapture, q: "queue.Queue", camera_cfg: CameraConfig, stop_event: threading.Event):
    """
    后台摄像头线程：专门负责控制帧率并读取摄像头画面
    """
    frame_interval = (
        (1.0 / float(camera_cfg.target_fps))
        if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0
        else 0.0
    )
    next_frame_ts = time.perf_counter()
    frame_idx = 0
    
    while not stop_event.is_set():
        # 1. 帧率控制 (限速)
        if frame_interval > 0:
            now = time.perf_counter()
            if now < next_frame_ts:
                time.sleep(next_frame_ts - now)
            next_frame_ts = max(next_frame_ts + frame_interval, time.perf_counter())

        # 2. 读取画面
        t0 = time.perf_counter()
        ok, frame = cap.read()
        read_ms = round((time.perf_counter() - t0) * 1000, 2)
        
        if not ok:
            break
            
        frame_idx += 1
        try:
            # 带超时的阻塞放入，以便能响应 stop_event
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
) -> None:
    """
    在程序运行结束时，根据配置生成并保存最终的统计报告。
    
    如果是 detect_only 模式，由于没有解码结果，会专门从检测记录里去汇总。
    否则，会基于 CSV 文件进行成功率、耗时的汇总分析。
    """
    if not (cfg.output.save and cfg.output.save_csv and cfg.output.save_summary and target_dir):
        return
        
    if cfg.task.mode == "detect_only":
        summary.write_detect_only_summary_from_yolo_csv(
            target_dir=target_dir,
            source=source,
            save=cfg.output.save,
            show=show_value,
            verbose=cfg.output.verbose,
            total_input_images=total_input_images,
        )
    else:
        summary.write_from_csv(
            target_dir=target_dir,
            source=source,
            save=cfg.output.save,
            show=show_value,
            verbose=cfg.output.verbose,
        )


def _run_image_mode(
    cfg: AppConfig,
    orchestrator: Orchestrator,
    visualizer: Visualizer,
    summary: SummaryReporter,
) -> Dict[str, Any]:
    files = _iter_image_files(cfg.task.source)  # 找出所有需要处理的图片文件
    if not files:
        raise FileNotFoundError(f"未找到可处理输入: {cfg.task.source}")
    target_dir = visualizer.get_save_dir() if cfg.output.save else None
    all_decode_count = 0
    all_detect_count = 0

    total_files = len(files)

    # ---------------------------------------------------------
    # 启动多线程预读队列 (Producer-Consumer 模式)
    # ---------------------------------------------------------
    q = queue.Queue(maxsize=2)
    prefetch_thread = threading.Thread(target=_image_prefetch_worker, args=(files, q), daemon=True)
    prefetch_thread.start()

    while True:
        item = q.get()
        if item is None:
            break
        idx, fp, img, read_ms = item

        save_ctx = {
            "save_preprocess_steps": cfg.output.save_preprocess_steps and bool(target_dir),
            "target_dir": target_dir,
            "file_name": Path(fp).name
        }
        out = orchestrator.run(image=img, save_ctx=save_ctx)    # 运行检测和解码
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
            visualizer.save_image(vis_img, fp, target_dir)
            if cfg.output.save_csv and cfg.task.mode in {"decode_only", "detect_decode"}:
                visualizer.save_csv(rows, fp, target_dir)
            if cfg.output.save_csv and cfg.task.mode in {"detect_only", "detect_decode"}:
                visualizer.save_yolo_csv(yolo_dets, fp, target_dir, time_stats=stats)

    if cfg.output.show:
        cv2.destroyAllWindows()
    _write_summary(cfg=cfg, summary=summary, target_dir=target_dir, source=cfg.task.source, show_value=cfg.output.show)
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
    """
    处理摄像头实时流模式的核心函数。
    
    工作流程：
    1. 初始化并打开 OpenCV 摄像头，设置目标帧率。
    2. 进入无限循环读取每一帧画面。
    3. 调用 orchestrator 对每一帧进行检测和解码。
    4. 将识别结果（检测框、文本等）绘制到画面上。
    5. 处理显示逻辑（弹窗、FPS显示）以及输出保存逻辑（存为视频或逐帧图片）。
    6. 结束时释放资源并输出统计报告。
    
    Args:
        cfg: 全局主配置 (包含运行模式、预处理参数等)
        camera_cfg: 摄像头专用配置 (包含摄像头ID、帧率、显示/保存控制)
        orchestrator: 核心调度器，负责执行检测与解码流水线
        visualizer: 负责将结果绘制到图像上的可视化工具
        summary: 负责统计和生成最终运行报告的工具
        
    Returns:
        包含本次运行统计数据的字典 (模式、处理帧数、成功次数等)
    """
    cap = cv2.VideoCapture(int(camera_cfg.camera_index))

    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头: {camera_cfg.camera_index}")
    if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0:  # 设置目标帧率
        cap.set(cv2.CAP_PROP_FPS, float(camera_cfg.target_fps))

    target_dir = visualizer.get_save_dir() if cfg.output.save else None # 保存目录
    frame_idx = 0   # 当前帧索引
    all_detect_count = 0    # 所有检测到的条码数量
    all_decode_count = 0    # 所有解码到的条码数量
    quit_ord = ord((camera_cfg.quit_key or "q")[0]) # 退出键,只支持第一个字符

    shown_fps = 0.0  # 显示的 FPS 值
    fps_ema = None # 滑动平均值，用于平滑显示的 FPS
    last_fps_tick = time.perf_counter()  # 上次更新 FPS 时间
    video_writer: Optional[cv2.VideoWriter] = None
    show_window = bool(camera_cfg.show_window)  # 是否显示弹窗

    # ---------------------------------------------------------
    # 启动多线程摄像头预读队列 (避免 IO 阻塞 GPU)
    # ---------------------------------------------------------
    q = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    prefetch_thread = threading.Thread(
        target=_camera_prefetch_worker, 
        args=(cap, q, camera_cfg, stop_event), 
        daemon=True
    )
    prefetch_thread.start()

    try:
        while True:
            item = q.get()
            if item is None:
                break
            frame_idx, frame, read_ms = item
            frame_name = f"camera_{camera_cfg.camera_index}_frame_{frame_idx:06d}.jpg"

            # ---------------------------------------------------------
            # 3. 核心业务：交给 Orchestrator 进行检测与解码
            # ---------------------------------------------------------
            save_ctx = {    # 保存上下文，包含是否保存预处理步骤、目标目录、文件名
                "save_preprocess_steps": cfg.output.save_preprocess_steps and bool(target_dir),
                "target_dir": target_dir,
                "file_name": frame_name
            }
            out = orchestrator.run(image=frame, save_ctx=save_ctx)
            
            # 统计并整理本帧的数据
            stats = dict(out.stats)
            stats["read_img_ms"] = read_ms
            rows = _to_row_items(out.decodes, stats)    # 转换为 CSV 行数据
            yolo_dets = _to_yolo_det_tuples(out.detections) # 转换为画图/保存 CSV 需要的扁平化元组列表
            all_detect_count += len(yolo_dets)
            all_decode_count += len([r for r in rows if r.get("data")])

            # ---------------------------------------------------------
            # 4. 画面可视化 (画框、画字、写 FPS)
            # ---------------------------------------------------------
            vis_img = frame.copy()
            if cfg.task.mode in {"detect_only", "detect_decode"} and yolo_dets:
                vis_img = visualizer.draw_yolo_detections(vis_img, yolo_dets) # 画检测框
            if cfg.task.mode in {"decode_only", "detect_decode"}:
                vis_img = visualizer.draw(vis_img, out.decodes) # 把解码出来的文字写在画面上
                
            shown_fps, fps_ema, last_fps_tick = _update_fps_counter(shown_fps, fps_ema, last_fps_tick)
            vis_img = _draw_camera_overlay( # 在左上角画上当前的 Mode、FPS 等状态信息
                vis_img=vis_img,
                camera_cfg=camera_cfg,
                mode_name=cfg.task.mode,
                frame_idx=frame_idx,
                fps=shown_fps,
            )

            # ---------------------------------------------------------
            # 5. 弹窗显示画面并监听退出按键
            # ---------------------------------------------------------
            if show_window:
                cv2.imshow(camera_cfg.window_title, vis_img)
                if cv2.waitKey(1) & 0xFF == quit_ord: # 如果用户按下了 q 键
                    stop_event.set()
                    break

            # ---------------------------------------------------------
            # 6. 数据保存 (存视频/存图片/存CSV)
            # ---------------------------------------------------------
            if cfg.output.save and target_dir:
                # 6.1 存视频
                if camera_cfg.save_video:
                    if video_writer is None: # 第一次进来的时候，初始化录像机
                        default_video_name = f"camera_{camera_cfg.camera_index}_{cfg.task.mode}.mp4"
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
                        video_writer.write(vis_img) # 把这一帧写入视频文件
                # 6.2 存逐帧图片
                elif camera_cfg.save_frames:
                    visualizer.save_image(vis_img, frame_name, target_dir)

                # 6.3 存 CSV 表格
                if cfg.output.save_csv and cfg.task.mode in {"decode_only", "detect_decode"}:
                    visualizer.save_csv(rows, frame_name, target_dir)
                if cfg.output.save_csv and cfg.task.mode in {"detect_only", "detect_decode"}:
                    visualizer.save_yolo_csv(yolo_dets, frame_name, target_dir, time_stats=stats)

            # ---------------------------------------------------------
            # 7. 达到最大帧数限制时自动退出
            # ---------------------------------------------------------
            if camera_cfg.max_frames is not None and frame_idx >= int(camera_cfg.max_frames):
                stop_event.set()
                break
    finally:
        stop_event.set()
        # 清空队列以解除生产者的阻塞
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
                
        # ---------------------------------------------------------
        # 8. 收尾工作：释放所有的硬件资源
        # ---------------------------------------------------------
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
        "mode": cfg.task.mode,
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
    default_config_path = str(Path(__file__).parent / "config/default_configs/config.yaml") # 获取默认配置文件的绝对路径
    parser = argparse.ArgumentParser()  # 创建命令行参数解析器，用于解析命令行参数
    parser.add_argument("--config", type=str, default=default_config_path, help="配置文件路径")
    args = parser.parse_args()  # 解析命令行参数

    _register_builtin_plugins() # 注册内置插件，包括检测器、解码器
    
    cfg = load_config(args.config)  # 加载配置文件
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
            indent=2,   # 打印时添加缩进，使输出更易读
        )
    )

if __name__ == "__main__":
    main()