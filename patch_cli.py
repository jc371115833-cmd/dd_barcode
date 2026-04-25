import re
from pathlib import Path

file_path = Path('src/dd_barcode/cli.py')
content = file_path.read_text('utf-8')

# 1. Add imports
if 'import queue' not in content:
    content = content.replace('import time\n', 'import time\nimport queue\nimport threading\n')

# 2. Add worker functions before _write_summary
workers_code = """
def _image_prefetch_worker(files: List[str], q: "queue.Queue"):
    \"\"\"
    后台读图线程：专门负责从硬盘读图，然后塞进队列中
    \"\"\"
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
    \"\"\"
    后台摄像头线程：专门负责控制帧率并读取摄像头画面
    \"\"\"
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

"""
if '_image_prefetch_worker' not in content:
    content = content.replace('def _write_summary(', workers_code + '\ndef _write_summary(')

# 3. Modify _run_image_mode
image_old = """    total_files = len(files)
    for idx, fp in enumerate(files, 1):
        t0 = time.perf_counter()
        img = _imread_unicode(fp)
        read_ms = round((time.perf_counter() - t0) * 1000, 2)

        save_ctx = {"""

image_new = """    total_files = len(files)

    # ---------------------------------------------------------
    # 启动多线程预读队列 (Producer-Consumer 模式)
    # ---------------------------------------------------------
    q = queue.Queue(maxsize=4)
    prefetch_thread = threading.Thread(target=_image_prefetch_worker, args=(files, q), daemon=True)
    prefetch_thread.start()

    while True:
        item = q.get()
        if item is None:
            break
        idx, fp, img, read_ms = item

        save_ctx = {"""
if 'q = queue.Queue(maxsize=4)' not in content:
    content = content.replace(image_old, image_new)

# 4. Modify _run_camera_mode
camera_old = """    frame_interval = (  # 计算目标帧率的间隔时间 (例如 30fps 就是 0.033秒/帧)
        (1.0 / float(camera_cfg.target_fps))
        if camera_cfg.target_fps and float(camera_cfg.target_fps) > 0
        else 0.0
    )
    next_frame_ts = time.perf_counter() # 记录下一帧应该在什么时候处理
    shown_fps = 0.0  # 显示的 FPS 值
    fps_ema = None # 滑动平均值，用于平滑显示的 FPS
    last_fps_tick = time.perf_counter()  # 上次更新 FPS 时间
    video_writer: Optional[cv2.VideoWriter] = None
    show_window = bool(camera_cfg.show_window)  # 是否显示弹窗

    try:
        while True:
            # ---------------------------------------------------------
            # 1. 帧率控制 (限速)
            # 如果处理太快，就强行 sleep 一会儿，保证不会跑满 CPU
            # ---------------------------------------------------------
            if frame_interval > 0:
                now = time.perf_counter()
                if now < next_frame_ts:
                    time.sleep(next_frame_ts - now)
                next_frame_ts = max(next_frame_ts + frame_interval, time.perf_counter())

            # ---------------------------------------------------------
            # 2. 读取画面
            # ---------------------------------------------------------
            ok, frame = cap.read()
            if not ok:
                break # 如果读不到画面了 (比如视频播完了或者摄像头断开了)，就退出循环
            frame_idx += 1
            frame_name = f"camera_{camera_cfg.camera_index}_frame_{frame_idx:06d}.jpg"

            # ---------------------------------------------------------
            # 3. 核心业务：交给 Orchestrator 进行检测与解码
            # ---------------------------------------------------------
            save_ctx = {    # 保存上下文，包含是否保存预处理步骤、目标目录、文件名"""

camera_new = """    shown_fps = 0.0  # 显示的 FPS 值
    fps_ema = None # 滑动平均值，用于平滑显示的 FPS
    last_fps_tick = time.perf_counter()  # 上次更新 FPS 时间
    video_writer: Optional[cv2.VideoWriter] = None
    show_window = bool(camera_cfg.show_window)  # 是否显示弹窗

    # ---------------------------------------------------------
    # 启动多线程摄像头预读队列 (避免 IO 阻塞 GPU)
    # ---------------------------------------------------------
    q = queue.Queue(maxsize=2)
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
            save_ctx = {    # 保存上下文，包含是否保存预处理步骤、目标目录、文件名"""
if 'stop_event = threading.Event()' not in content:
    content = content.replace(camera_old, camera_new)

# 5. Modify quit condition and finally block
camera_quit_old1 = """                if cv2.waitKey(1) & 0xFF == quit_ord: # 如果用户按下了 q 键
                    break"""
camera_quit_new1 = """                if cv2.waitKey(1) & 0xFF == quit_ord: # 如果用户按下了 q 键
                    stop_event.set()
                    break"""
content = content.replace(camera_quit_old1, camera_quit_new1)

camera_quit_old2 = """            if camera_cfg.max_frames is not None and frame_idx >= int(camera_cfg.max_frames):
                break"""
camera_quit_new2 = """            if camera_cfg.max_frames is not None and frame_idx >= int(camera_cfg.max_frames):
                stop_event.set()
                break"""
content = content.replace(camera_quit_old2, camera_quit_new2)

camera_finally_old = """    finally:
        # ---------------------------------------------------------
        # 8. 收尾工作：释放所有的硬件资源
        # ---------------------------------------------------------
        cap.release()"""
camera_finally_new = """    finally:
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
        cap.release()"""
content = content.replace(camera_finally_old, camera_finally_new)

# Also update stats["read_img_ms"] = 0.0 -> read_ms in camera
content = content.replace('stats["read_img_ms"] = 0.0', 'stats["read_img_ms"] = read_ms')


file_path.write_text(content, 'utf-8')
print("Successfully patched cli.py")
