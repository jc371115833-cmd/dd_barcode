from dd_barcode import BarcodeScanner

# Jetson CSI 摄像头专用的 GStreamer 管道
# 如果您使用的是 USB 摄像头，可以将 source 改为直接使用 0 或 1，或者使用 V4L2 管道：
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

# 初始化扫描器并启动摄像头模式
# 注意：在没有显示器的远程 SSH 环境下，无法弹出实时窗口，需将 show 设为 False
scanner = BarcodeScanner(
    mode="detect_decode",          # detect_decode | detect_only | decode_only 三种模式
    source=gstreamer_pipeline,     # 传入 GStreamer 管道字符串代替默认的整数 0
    show=True,                    # 没有物理显示器时，必须关闭显示，否则 cv2.imshow 会报错
    save=False,                    # 是否保存结果（包括图片、视频、CSV）
)

result = scanner.scan()
