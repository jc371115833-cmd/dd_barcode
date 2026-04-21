import csv
from pathlib import Path
from typing import Any, Dict, List


class SummaryReporter:
    def write_from_csv(self, target_dir: str, source: str, save: bool, show: bool, verbose: bool) -> None:
        csv_path = Path(target_dir) / "result.csv"
        if not csv_path.exists():
            return

        def _to_float(v: Any) -> float:
            try:
                return float(v)
            except (TypeError, ValueError):
                return 0.0

        per_image: Dict[str, Dict[str, Any]] = {}
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                file_name = (row.get("File Name") or "").strip()
                if not file_name:
                    continue
                if file_name not in per_image:
                    per_image[file_name] = {
                        "success": False,
                        "total_ms": _to_float(row.get("Total Time(ms)")),
                        "read_ms": _to_float(row.get("Read Time(ms)")),
                        "pre_ms": _to_float(row.get("Preprocess Time(ms)")),
                        "det_ms": _to_float(row.get("Detect Time(ms)")),
                    }
                if (row.get("Content") or "").strip():
                    per_image[file_name]["success"] = True

        if not per_image:
            return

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
        avg_pre_ms = _avg(all_items, "pre_ms")
        avg_det_ms = _avg(all_items, "det_ms")
        avg_total_ms = _avg(all_items, "total_ms")
        avg_success_total_ms = _avg(success_items, "total_ms")
        avg_fail_total_ms = _avg(fail_items, "total_ms")

        summary_path = Path(target_dir) / "summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("=" * 48 + "\n")
            f.write("YOLO-ZXing Summary (Image-Level)\n")
            f.write("=" * 48 + "\n\n")
            f.write("[解码率统计（按图片）]\n")
            f.write(f"总图片数: {total_count}\n")
            f.write(f"成功图片数: {success_count}\n")
            f.write(f"失败图片数: {fail_count}\n")
            f.write(f"解码率: {round(success_rate, 2)}%\n\n")
            f.write("[时间统计]\n")
            f.write(f"全部图片平均时间 - Read Time(ms): {avg_read_ms}\n")
            f.write(f"全部图片平均时间 - Preprocess Time(ms): {avg_pre_ms}\n")
            f.write(f"全部图片平均时间 - Detect Time(ms): {avg_det_ms}\n")
            f.write(f"全部图片平均时间 - Total Time(ms): {avg_total_ms}\n")
            f.write(f"成功图片平均时间 - Total Time(ms): {avg_success_total_ms}\n")
            f.write(f"失败图片平均时间 - Total Time(ms): {avg_fail_total_ms}\n\n")
            f.write("[本次运行参数]\n")
            f.write(f"source: {source}\n")
            f.write(f"save: {save}\n")
            f.write(f"show: {show}\n")
            f.write(f"verbose: {verbose}\n")
