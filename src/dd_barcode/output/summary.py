"""汇总报表生成器。"""

import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


class SummaryReporter:
    """根据 CSV 结果生成文本 summary。"""

    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    @staticmethod
    def _to_float(v: Any) -> float:
        """安全转换为浮点数。"""

        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    def _count_source_images(self, source: str) -> int:
        """统计输入源中的图片数量。"""

        p = Path(source)
        if p.is_file():
            return 1
        if p.is_dir():
            return len([x for x in p.iterdir() if x.is_file() and x.suffix.lower() in self._IMAGE_EXTS])
        return 0

    def write_from_csv(
        self,
        target_dir: str,
        source: str,
        save: bool,
        show: bool,
        verbose: bool,
        eval_results: Dict[str, float] = None,
        decoder_name: str = "",
        decoder_router_enabled: bool = False,
        default_decoder_name: str = "",
    ) -> None:
        """根据 `result.csv` 生成综合 summary。"""

        csv_path = Path(target_dir) / "result.csv"
        if not csv_path.exists():
            return

        per_image: Dict[str, Dict[str, Any]] = {}
        decoded_type_counter: Counter = Counter()
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_name = (row.get("File Name") or "").strip()
                if not file_name:
                    continue
                if file_name not in per_image:
                    per_image[file_name] = {
                        "success": False,
                        "total_ms": self._to_float(row.get("Total Time(ms)")),
                        "read_ms": self._to_float(row.get("Read Time(ms)")),
                        "wait_ms": self._to_float(row.get("Wait Time(ms)")),
                        "pre_ms": self._to_float(row.get("Preprocess Time(ms)")),
                        "pre_dec_ms": self._to_float(row.get("Preprocess Decoder Time(ms)")),
                        "det_ms": self._to_float(row.get("Detect Time(ms)")),
                        "yolo_det_ms": self._to_float(row.get("YOLO Detect Time(ms)")),
                        "decoder_det_ms": self._to_float(
                            row.get("Decoder Detect Time(ms)")
                            or row.get("ZXing Detect Time(ms)")
                        ),
                    }
                if (row.get("Content") or "").strip():
                    per_image[file_name]["success"] = True
                    barcode_type = (row.get("Barcode Type") or "").strip()
                    if barcode_type:
                        decoded_type_counter[barcode_type] += 1

        if not per_image:
            return

        yolo_csv_path = Path(target_dir) / "yolo_detections.csv"
        yolo_type_counter: Counter = Counter()
        if yolo_csv_path.exists():
            with open(yolo_csv_path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cls_name = (row.get("YOLO Class") or "").strip()
                    if cls_name:
                        yolo_type_counter[cls_name] += 1

        total_count = len(per_image)
        success_items = [v for v in per_image.values() if v["success"]]
        fail_items = [v for v in per_image.values() if not v["success"]]
        success_count = len(success_items)
        fail_count = len(fail_items)
        success_rate = (success_count / total_count * 100.0) if total_count else 0.0

        def _avg(items: List[Dict[str, Any]], key: str) -> float:
            if not items:
                return 0.0
            return round(sum(float(x.get(key, 0.0)) for x in items) / len(items), 2)

        all_items = list(per_image.values())
        avg_read_ms = _avg(all_items, "read_ms")
        avg_wait_ms = _avg(all_items, "wait_ms")
        avg_pre_ms = _avg(all_items, "pre_ms")
        avg_pre_dec_ms = _avg(all_items, "pre_dec_ms")
        avg_det_ms = _avg(all_items, "det_ms")
        avg_yolo_det_ms = _avg(all_items, "yolo_det_ms")
        avg_decoder_det_ms = _avg(all_items, "decoder_det_ms")
        avg_total_ms = _avg(all_items, "total_ms")
        avg_success_total_ms = _avg(success_items, "total_ms")
        avg_fail_total_ms = _avg(fail_items, "total_ms")

        summary_path = Path(target_dir) / "summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("=" * 48 + "\n")
            f.write("YOLO-Decoder Summary (Image-Level)\n")
            f.write("=" * 48 + "\n\n")
            f.write("[解码率统计（按图片）]\n")
            f.write(f"总图片数: {total_count}\n")
            f.write(f"成功图片数: {success_count}\n")
            f.write(f"失败图片数: {fail_count}\n")
            f.write(f"解码率: {round(success_rate, 2)}%\n\n")
            f.write("[时间统计]\n")
            f.write(f"全部图片平均时间 - Read Time(ms): {avg_read_ms}\n")
            f.write(f"全部图片平均时间 - Wait Time(ms): {avg_wait_ms}\n")
            f.write(f"全部图片平均时间 - Preprocess Time(ms): {avg_pre_ms}\n")
            f.write(f"全部图片平均时间 - Preprocess Decoder Time(ms): {avg_pre_dec_ms}\n")
            f.write(f"全部图片平均时间 - Detect Time(ms): {avg_det_ms}\n")
            if avg_yolo_det_ms > 0 or avg_decoder_det_ms > 0:
                f.write(f"全部图片平均时间 - YOLO Detect Time(ms): {avg_yolo_det_ms}\n")
                f.write(f"全部图片平均时间 - Decoder Detect Time(ms): {avg_decoder_det_ms}\n")
            f.write(f"全部图片平均时间 - Total Time(ms): {avg_total_ms}\n")
            f.write(f"成功图片平均时间 - Total Time(ms): {avg_success_total_ms}\n")
            f.write(f"失败图片平均时间 - Total Time(ms): {avg_fail_total_ms}\n\n")

            if eval_results:
                f.write("[YOLO 检测指标评估 (基于 GT)]\n")
                for k, v in eval_results.items():
                    f.write(f"{k}: {v:.4f}\n")
                f.write("\n")

            if yolo_type_counter:
                f.write("[类别数量统计 - YOLO 检测到]\n")
                for cls_name, count in sorted(yolo_type_counter.items(), key=lambda x: (-x[1], x[0])):
                    f.write(f"{cls_name}: {count}\n")
                f.write("\n")

                f.write("[类别数量统计 - 解码到]\n")
                if decoded_type_counter:
                    for code_type, count in sorted(decoded_type_counter.items(), key=lambda x: (-x[1], x[0])):
                        f.write(f"{code_type}: {count}\n")
                else:
                    f.write("无\n")
                f.write("\n")
            else:
                f.write("[类别数量统计 - 解码到]\n")
                if decoded_type_counter:
                    for code_type, count in sorted(decoded_type_counter.items(), key=lambda x: (-x[1], x[0])):
                        f.write(f"{code_type}: {count}\n")
                else:
                    f.write("无\n")
                f.write("\n")
            f.write("[本次运行参数]\n")
            f.write(f"source: {source}\n")
            f.write(f"save: {save}\n")
            f.write(f"show: {show}\n")
            f.write(f"verbose: {verbose}\n")
            if decoder_name:
                f.write(f"decoder: {decoder_name}\n")
            f.write(f"decoder_router_enabled: {decoder_router_enabled}\n")
            if default_decoder_name:
                f.write(f"decoder_router_default: {default_decoder_name}\n")

    def write_detect_only_summary_from_yolo_csv(
        self,
        target_dir: str,
        source: str,
        save: bool,
        show: bool,
        verbose: bool,
        total_input_images: Any = None,
        eval_results: Dict[str, float] = None,
        decoder_name: str = "",
        decoder_router_enabled: bool = False,
        default_decoder_name: str = "",
    ) -> None:
        """根据 `yolo_detections.csv` 生成 detect-only 模式 summary。"""

        yolo_csv_path = Path(target_dir) / "yolo_detections.csv"
        if not yolo_csv_path.exists():
            return
        if total_input_images is None:
            total_input_images = self._count_source_images(source)
        else:
            total_input_images = int(total_input_images)
        per_image: Dict[str, Dict[str, Any]] = {}
        yolo_type_counter: Counter = Counter()
        conf_sum = 0.0
        conf_count = 0

        with open(yolo_csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_name = (row.get("File Name") or "").strip()
                if not file_name:
                    continue
                if file_name not in per_image:
                    per_image[file_name] = {
                        "det_count": 0,
                        "total_ms": self._to_float(row.get("Total Time(ms)")),
                        "read_ms": self._to_float(row.get("Read Time(ms)")),
                        "wait_ms": self._to_float(row.get("Wait Time(ms)")),
                        "pre_ms": self._to_float(row.get("Preprocess Time(ms)")),
                        "pre_dec_ms": self._to_float(row.get("Preprocess Decoder Time(ms)")),
                        "det_ms": self._to_float(row.get("Detect Time(ms)")),
                        "yolo_det_ms": self._to_float(row.get("YOLO Detect Time(ms)")),
                        "decoder_det_ms": self._to_float(
                            row.get("Decoder Detect Time(ms)")
                            or row.get("ZXing Detect Time(ms)")
                        ),
                    }

                cls_name = (row.get("YOLO Class") or "").strip()
                if cls_name:
                    per_image[file_name]["det_count"] += 1
                    yolo_type_counter[cls_name] += 1
                    conf_sum += self._to_float(row.get("YOLO Confidence"))
                    conf_count += 1

        if not per_image:
            return

        total_detections = sum(int(v["det_count"]) for v in per_image.values())
        total_count = total_input_images if total_input_images > 0 else len(per_image)
        success_items = [v for v in per_image.values() if int(v["det_count"]) > 0]
        fail_items = [v for v in per_image.values() if int(v["det_count"]) <= 0]
        detected_image_count = len(success_items)
        not_detected_image_count = (
            max(total_count - detected_image_count, 0) if total_count > 0 else 0
        )
        avg_det_per_image = round(total_detections / total_count, 2) if total_count else 0.0
        avg_det_per_detected_image = (
            round(total_detections / detected_image_count, 2) if detected_image_count else 0.0
        )
        avg_conf = round(conf_sum / conf_count, 4) if conf_count else 0.0
        all_items = list(per_image.values())

        def _avg(items: List[Dict[str, Any]], key: str) -> float:
            if not items:
                return 0.0
            return round(sum(float(x.get(key, 0.0)) for x in items) / len(items), 2)

        avg_read_ms = _avg(all_items, "read_ms")
        avg_wait_ms = _avg(all_items, "wait_ms")
        avg_pre_ms = _avg(all_items, "pre_ms")
        avg_pre_dec_ms = _avg(all_items, "pre_dec_ms")
        avg_det_ms = _avg(all_items, "det_ms")
        avg_yolo_det_ms = _avg(all_items, "yolo_det_ms")
        avg_total_ms = _avg(all_items, "total_ms")
        avg_success_total_ms = _avg(success_items, "total_ms")
        avg_fail_total_ms = _avg(fail_items, "total_ms")

        summary_path = Path(target_dir) / "summary_detect_only.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("=" * 48 + "\n")
            f.write("YOLO Detect-Only Summary (Image-Level)\n")
            f.write("=" * 48 + "\n\n")
            f.write("[检测统计（按图片）]\n")
            f.write(f"输入图片总数: {total_count}\n")
            f.write(f"检测到目标的图片数: {detected_image_count}\n")
            f.write(f"未检测到目标的图片数: {not_detected_image_count}\n")
            f.write(f"目标总数量: {total_detections}\n")
            f.write(f"平均每张图片检测数量: {avg_det_per_image}\n")
            f.write(f"平均每张命中图片检测数量: {avg_det_per_detected_image}\n")
            f.write(f"平均检测置信度: {avg_conf}\n\n")
            f.write("[时间统计]\n")
            f.write(f"全部图片平均时间 - Read Time(ms): {avg_read_ms}\n")
            f.write(f"全部图片平均时间 - Wait Time(ms): {avg_wait_ms}\n")
            f.write(f"全部图片平均时间 - Preprocess Time(ms): {avg_pre_ms}\n")
            f.write(f"全部图片平均时间 - Preprocess Decoder Time(ms): {avg_pre_dec_ms}\n")
            f.write(f"全部图片平均时间 - Detect Time(ms): {avg_det_ms}\n")
            f.write(f"全部图片平均时间 - YOLO Detect Time(ms): {avg_yolo_det_ms}\n")
            f.write(f"全部图片平均时间 - Total Time(ms): {avg_total_ms}\n")
            f.write(f"成功定位图片平均时间 - Total Time(ms): {avg_success_total_ms}\n")
            f.write(f"未定位到图片平均时间 - Total Time(ms): {avg_fail_total_ms}\n\n")

            if eval_results:
                f.write("[YOLO 检测指标评估 (基于 GT)]\n")
                for k, v in eval_results.items():
                    f.write(f"{k}: {v:.4f}\n")
                f.write("\n")

            f.write("[类别数量统计 - YOLO 检测到]\n")
            if yolo_type_counter:
                for cls_name, count in sorted(yolo_type_counter.items(), key=lambda x: (-x[1], x[0])):
                    f.write(f"{cls_name}: {count}\n")
            else:
                f.write("无\n")
            f.write("\n")
            f.write("[本次运行参数]\n")
            f.write(f"source: {source}\n")
            f.write(f"save: {save}\n")
            f.write(f"show: {show}\n")
            f.write(f"verbose: {verbose}\n")
            if decoder_name:
                f.write(f"decoder: {decoder_name}\n")
            f.write(f"decoder_router_enabled: {decoder_router_enabled}\n")
            if default_decoder_name:
                f.write(f"decoder_router_default: {default_decoder_name}\n")
