from dd_barcode import BarcodeScanner
from dd_barcode.results import ScanResults

# 最小可运行示例：
# 1. 按需修改 source 为单图、文件夹或 "camera"
# 2. 运行 `python main.py`
# 3. 终端会打印检测框数量、解码数量与位置
scanner = BarcodeScanner(
    # 默认参数位于src\dd_barcode\config\default_configs\config.yaml
    mode="detect_decode",          # detect_decode | detect_only | decode_only 三种模式
    # source="camera",                # 摄像头："camera"
    source="C:/Users/ROG/Desktop/二维码数据集/最终数据集/merged_code10532_single/val/images",                        # 支持输入：图片 | 文件夹
    max_det=1,                     # 可选：覆盖 config.yaml 中 detector.params.max_det
    show=False,
)

result = scanner.scan()


if result:
    if isinstance(result, ScanResults):
        print(f"共处理 {len(result)} 张图片")
        print(f"检测到 {result.total_detections} 个条码框")
        print(f"✅解码到 {result.total_codes} 个条码")
    else:
        # detections 是 YOLO 的候选框结果，包含位置和置信度。
        print(f"检测到 {len(result.detections)} 个条码框:")
        for det in result.detections:
            print(f"  bbox={det.bbox}, score={det.score:.4f}")

        # result 本身可直接遍历，遍历到的是每一条 DecodeResult。
        print(f"✅解码到 {len(result)} 个条码:")
        for code in result:
            print(f"  [{code.code_type}] {code.text}  @ {code.bbox}")
else:
    print("未识别到条码")
