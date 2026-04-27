from dd_barcode import BarcodeScanner

# Jetson CSI 摄像头专用示例。
# 这里的 source 不是普通整数索引，而是一整段 GStreamer 管道字符串，
# OpenCV 会通过 CAP_GSTREAMER 打开该视频流。
#
# 如果你使用的是 USB 摄像头，可以把 source 改成 `0` / `1`，
# 或者改成下面这种 V4L2 管道：
# gstreamer_pipeline = "v4l2src device=/dev/video0 ! video/x-raw, width=640, height=480, framerate=30/1 ! videoconvert ! appsink"
gstreamer_pipeline = (
    "nvarguscamerasrc ! "
    "video/x-raw(memory:NVMM), width=(int)1280, height=(int)720, format=(string)NV12, framerate=(fraction)30/1 ! "
    "nvvidconv flip-method=0 ! "
    "video/x-raw, width=(int)1280, height=(int)720, format=(string)BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=(string)BGR ! appsink drop=true sync=false"
)

print(f"正在尝试使用 GStreamer 管道打开 Jetson 摄像头: \n{gstreamer_pipeline}")

# 初始化扫描器并启动摄像头模式。
# 注意：如果在远程 SSH、Docker 或没有桌面的环境里运行，
# `cv2.imshow` 无法弹窗，此时请把 show 改为 False。
scanner = BarcodeScanner(
    mode="detect_decode",      # detect_decode | detect_only | decode_only
    source=gstreamer_pipeline, # 传入 GStreamer 管道字符串
    show=True,                 # 无物理显示器时请设为 False
    save=False,                # 是否保存图片、视频、CSV
)

result = scanner.scan()

# 摄像头模式下返回的是 ScanResults，里面按“帧”保存结果。
print(result.summary())
