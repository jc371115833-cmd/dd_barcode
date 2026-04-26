from dd_barcode import BarcodeScanner

scanner = BarcodeScanner(
    # 默认参数位于src\dd_barcode\config\default_configs\config.yaml
    mode="detect_decode",          # detect_decode | detect_only | decode_only 三种模式
    # source="camera",                # 摄像头："camera"
    source="test1.jpg",                        # 支持输入：图片 | 文件夹
    show=False,
)

result = scanner.scan()


if result:
    print(f"🔴检测到 {len(result.detections)} 个条码框:\n", [(d.bbox, d.score) for d in result.detections])
    print(f"✅解码到 {len(result)} 个条码:")
    for code in result:
        print(f"  [{code.code_type}] {code.text}  @ {code.bbox}")
else:
    print("未识别到条码")
