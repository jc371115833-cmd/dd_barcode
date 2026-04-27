"""面向用户的高层扫描入口。

`BarcodeScanner` 的目标是提供类似 ultralytics 的极简调用体验：

- `scanner("test.jpg")` 扫描单张图片
- `scanner.scan("images/")` 批量扫描文件夹
- `scanner.scan(0)` 或传入 GStreamer 管道做摄像头实时读码
"""

import os
import time
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from .cli import _register_builtin_plugins, _imread_unicode, _iter_image_files, _to_row_items, _to_yolo_det_tuples, _draw_camera_overlay, _update_fps_counter, _write_summary
from .config import AppConfig, load_camera_config, load_config
from .core import Orchestrator
from .output import SummaryReporter, Visualizer
from .results import ScanResult, ScanResults

_DEFAULT_CONFIG_DIR = Path(__file__).parent / "config" / "default_configs"


class BarcodeScanner:
    """对外暴露的统一扫描入口。

    这个类把配置加载、插件注册、Orchestrator 调度、结果可视化与保存
    都封装起来，调用方只需要关心输入源和返回结果。
    """

    def __init__(
        self,
        config: Optional[Union[str, AppConfig]] = None,
        mode: Optional[str] = None,
        source: Optional[Union[str, int]] = None,
        max_det: Optional[int] = None,
        show: Optional[bool] = None,
        save: Optional[bool] = None,
        save_dir: Optional[str] = None,
        verbose: Optional[bool] = None,
    ):
        """初始化扫描器。

        Args:
            config: 配置文件路径或 `AppConfig` 实例；为空时加载默认配置。
            mode: 运行模式，可覆盖配置文件中的 `task.mode`。
            source: 默认输入源，可为图片、文件夹、摄像头索引或管道字符串。
            max_det: YOLO 最多保留的检测框数量，写入 `detector.params.max_det`。
            show: 是否弹窗显示结果。
            save: 是否保存可视化结果和 CSV。
            save_dir: 保存目录。
            verbose: 是否打印批处理进度。
        """

        # 先注册内置 detector / decoder，后续 Orchestrator 才能正常按名字构建。
        _register_builtin_plugins()

        if config is None:
            self._config = load_config(str(_DEFAULT_CONFIG_DIR / "config.yaml"))
        elif isinstance(config, str):
            self._config = load_config(config)
        elif isinstance(config, AppConfig):
            self._config = config
        else:
            raise TypeError(f"config must be str, AppConfig, or None, got {type(config)}")

        if mode is not None:
            self._config.task.mode = mode
        if source is not None:
            self._config.task.source = source
        if max_det is not None:
            self._config.detector.params["max_det"] = int(max_det)
        if show is not None:
            self._config.output.show = show
        if save is not None:
            self._config.output.save = save
        if save_dir is not None:
            self._config.output.save_dir = save_dir
        if verbose is not None:
            self._config.output.verbose = verbose

        self._orchestrator = Orchestrator(self._config)
        self._visualizer = Visualizer(draw_text=True, save_dir=self._config.output.save_dir)
        self._summary = SummaryReporter()

    def __call__(
        self,
        source: Union[str, np.ndarray],
    ) -> ScanResult:
        """让实例可像函数一样直接调用，默认处理单张图像。"""

        return self._scan_single(source)

    def scan(
        self,
        source: Optional[Union[str, int]] = None,
        mode: Optional[str] = None,
        show: Optional[bool] = None,
        save: Optional[bool] = None,
        save_dir: Optional[str] = None,
        verbose: Optional[bool] = None,
    ) -> Union[ScanResult, ScanResults]:
        """按输入源类型自动分发到单图、文件夹或摄像头模式。"""

        if mode is not None:
            self._config.task.mode = mode
            self._orchestrator = Orchestrator(self._config)
        if show is not None:
            self._config.output.show = show
        if save is not None:
            self._config.output.save = save
        if save_dir is not None:
            self._config.output.save_dir = save_dir
            self._visualizer.save_dir = save_dir
        if verbose is not None:
            self._config.output.verbose = verbose

        src = source if source is not None else self._config.task.source

        # 既支持整数摄像头索引，也支持 "camera" 约定值，以及
        # Jetson / RTSP / HTTP 等字符串视频源。
        is_camera_str = isinstance(src, str) and any(kw in src for kw in ["nvarguscamerasrc", "v4l2src", "rtsp://", "http://"])
        if isinstance(src, int) or src == "camera" or is_camera_str:
            camera_index = 0 if src == "camera" else src
            return self._scan_camera(camera_index)

        p = Path(src)
        if p.is_dir():
            return self._scan_batch(str(p))

        return self._scan_single(src)

    def _scan_single(
        self,
        source: Union[str, np.ndarray],
        target_dir: Optional[str] = None,
    ) -> ScanResult:
        """扫描单张图片并返回单图结果对象。"""

        if isinstance(source, str):
            image_path = str(source)
            image = _imread_unicode(image_path)
        elif isinstance(source, np.ndarray):
            image_path = None
            image = source
        else:
            raise TypeError(f"source must be str or np.ndarray, got {type(source)}")

        if target_dir is None and self._config.output.save:
            target_dir = self._visualizer.get_save_dir()
        file_name = Path(image_path).name if image_path else "unknown.jpg"

        # save_ctx 会传递给预处理和输出模块，用于命名中间结果文件。
        save_ctx = {
            "save_preprocess_steps": self._config.output.save_preprocess_steps and bool(target_dir),
            "target_dir": target_dir,
            "file_name": file_name,
        }
        out = self._orchestrator.run(image=image, save_ctx=save_ctx)

        # 为保存 CSV / 绘制检测框准备扁平化数据。
        rows = _to_row_items(out.decodes, out.stats)
        yolo_dets = _to_yolo_det_tuples(out.detections)

        vis_img = image.copy()
        if self._config.task.mode in {"detect_only", "detect_decode"} and yolo_dets:
            vis_img = self._visualizer.draw_yolo_detections(vis_img, yolo_dets)
        if self._config.task.mode in {"decode_only", "detect_decode"}:
            vis_img = self._visualizer.draw(vis_img, out.decodes)

        if self._config.output.show:
            cv2.imshow("Barcode Result", vis_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        if self._config.output.save and target_dir:
            self._visualizer.save_image(vis_img, image_path or file_name, target_dir)
            if self._config.output.save_csv and self._config.task.mode in {"decode_only", "detect_decode"}:
                self._visualizer.save_csv(rows, image_path or file_name, target_dir)
            if self._config.output.save_csv and self._config.task.mode in {"detect_only", "detect_decode"}:
                self._visualizer.save_yolo_csv(yolo_dets, image_path or file_name, target_dir, time_stats=out.stats)

        return ScanResult(
            decodes=out.decodes,
            detections=out.detections,
            stats=out.stats,
            image_path=image_path,
        )

    def _scan_batch(self, folder_path: str) -> ScanResults:
        """扫描文件夹中的所有图片，并返回批量结果对象。"""

        files = _iter_image_files(folder_path)
        if not files:
            raise FileNotFoundError(f"未找到可处理图片: {folder_path}")

        target_dir = self._visualizer.get_save_dir() if self._config.output.save else None
        results = ScanResults()
        total_files = len(files)

        for idx, fp in enumerate(files, 1):
            result = self._scan_single(fp, target_dir=target_dir)
            results.append(result)

            if self._config.output.show:
                cv2.waitKey(1)

            if self._config.output.verbose:
                detect_text = "成功" if result.detections else "N/A"
                decode_text = "成功" if result.decodes else "失败"
                print(f"[{idx}/{total_files}] {Path(fp).name} | 定位: {detect_text} | 解码: {decode_text}")

        if self._config.output.show:
            cv2.destroyAllWindows()

        _write_summary(
            cfg=self._config,
            summary=self._summary,
            target_dir=target_dir,
            source=folder_path,
            show_value=self._config.output.show,
        )
        return results

    def _scan_camera(self, camera_index: Union[int, str] = 0) -> ScanResults:
        """执行摄像头/视频流扫描。

        `camera_index` 既可以是普通整数索引，也可以是 GStreamer/RTSP 等
        字符串视频源。
        """

        camera_cfg_path = self._config.task.camera_config_path
        if not Path(camera_cfg_path).is_absolute():
            camera_cfg_path = str(_DEFAULT_CONFIG_DIR / camera_cfg_path)
        camera_cfg = load_camera_config(camera_cfg_path)

        # 先完成模型预热，避免打开相机后首帧推理阻塞太久，导致 Jetson 侧采集缓冲堆积。
        detector = getattr(self._orchestrator, "detector", None)
        if detector is not None and hasattr(detector, "warmup"):
            detector.warmup()

        if isinstance(camera_index, str) and not camera_index.isdigit():
            # Jetson、RTSP 等场景走字符串视频源，由 OpenCV 的 GStreamer 后端接管。
            cap = cv2.VideoCapture(camera_index, cv2.CAP_GSTREAMER)
        else:
            # Windows 下显式使用 DirectShow，避免 MSMF 抓帧兼容性问题。
            cap = cv2.VideoCapture(int(camera_index), cv2.CAP_DSHOW)

        if not cap.isOpened():
            raise RuntimeError(f"无法打开摄像头: {camera_index}")

        target_dir = self._visualizer.get_save_dir() if self._config.output.save else None
        # 实时视频流默认只保留最近一小段结果历史，避免长时间运行时内存持续增长。
        results = ScanResults(history_limit=200)
        frame_idx = 0
        quit_ord = ord((camera_cfg.quit_key or "q")[0])

        shown_fps = 0.0
        fps_ema: Optional[float] = None
        last_fps_tick = time.perf_counter()
        show_window = bool(self._config.output.show)
        video_writer = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1

                # 管道字符串很长，不适合直接放进文件名，这里做一个安全简化。
                safe_cam_id = str(camera_index).split()[0] if isinstance(camera_index, str) else camera_index
                frame_name = f"camera_{safe_cam_id}_frame_{frame_idx:06d}.jpg"
                save_ctx = {
                    "save_preprocess_steps": self._config.output.save_preprocess_steps and bool(target_dir),
                    "target_dir": target_dir,
                    "file_name": frame_name,
                }
                out = self._orchestrator.run(image=frame, save_ctx=save_ctx)
                rows = _to_row_items(out.decodes, out.stats)
                yolo_dets = _to_yolo_det_tuples(out.detections)

                result = ScanResult(
                    decodes=out.decodes,
                    detections=out.detections,
                    stats=out.stats,
                    image_path=frame_name,
                )
                results.append(result)

                vis_img = frame.copy()
                if self._config.task.mode in {"detect_only", "detect_decode"} and yolo_dets:
                    vis_img = self._visualizer.draw_yolo_detections(vis_img, yolo_dets)
                if self._config.task.mode in {"decode_only", "detect_decode"}:
                    vis_img = self._visualizer.draw(vis_img, out.decodes)

                shown_fps, fps_ema, last_fps_tick = _update_fps_counter(shown_fps, fps_ema, last_fps_tick)
                vis_img = _draw_camera_overlay(
                    vis_img=vis_img,
                    camera_cfg=camera_cfg,
                    mode_name=self._config.task.mode,
                    frame_idx=frame_idx,
                    fps=shown_fps,
                )

                if show_window:
                    cv2.imshow(camera_cfg.window_title, vis_img)
                    if cv2.waitKey(1) & 0xFF == quit_ord:
                        break

                if self._config.output.save and target_dir:
                    if camera_cfg.save_video:
                        if video_writer is None:
                            safe_cam_id = str(camera_index).split()[0] if isinstance(camera_index, str) else camera_index
                            video_name = camera_cfg.video_name or f"camera_{safe_cam_id}_{self._config.task.mode}.mp4"
                            video_path = os.path.join(target_dir, video_name)
                            fps = float(camera_cfg.video_fps or camera_cfg.target_fps or 20.0)
                            fourcc = cv2.VideoWriter_fourcc(*((camera_cfg.video_codec or "mp4v")[:4]))
                            video_writer = cv2.VideoWriter(video_path, fourcc, max(1.0, fps), (vis_img.shape[1], vis_img.shape[0]))
                        
                        if video_writer is not None and video_writer.isOpened():
                            video_writer.write(vis_img)
                    elif camera_cfg.save_frames:
                        self._visualizer.save_image(vis_img, frame_name, target_dir)
                        
                    if self._config.output.save_csv:
                        if self._config.task.mode in {"decode_only", "detect_decode"}:
                            self._visualizer.save_csv(rows, frame_name, target_dir)
                        if self._config.task.mode in {"detect_only", "detect_decode"}:
                            self._visualizer.save_yolo_csv(yolo_dets, frame_name, target_dir, time_stats=out.stats)

                if camera_cfg.max_frames is not None and frame_idx >= int(camera_cfg.max_frames):
                    break
        except KeyboardInterrupt:
            print("\n[INFO] 接收到中断信号，正在保存录像并退出...")
        finally:
            cap.release()
            if video_writer is not None:
                video_writer.release()
            if show_window:
                cv2.destroyAllWindows()

        _write_summary(
            cfg=self._config,
            summary=self._summary,
            target_dir=target_dir,
            source=f"camera:{camera_index}",
            show_value=show_window,
            total_input_images=frame_idx,
        )
        return results
