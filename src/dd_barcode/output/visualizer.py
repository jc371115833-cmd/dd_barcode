import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from dd_barcode.core.entities import DecodeResult


class Visualizer:
    def __init__(self, draw_text: bool = True, save_dir: Optional[str] = None) -> None:
        self.draw_text = draw_text
        self.save_dir = save_dir
        self.draw_color_dm = (255, 0, 0)    # 红色
        self.draw_color_qr = (0, 0, 255)    # 蓝色
        self.draw_color_other = (0, 255, 0)  # 绿色

    def draw(self, image: np.ndarray, items: List[DecodeResult]) -> np.ndarray:
        display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
        for item in items:
            if item.bbox is None:
                continue
            x, y, w, h = item.bbox
            color = self._pick_color(item.code_type)
            cv2.rectangle(display_img, (x, y), (x + w, y + h), color, 2)
            if self.draw_text:
                label = f"[{item.code_type}] {item.text}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.5, 1)
                text_y = max(y - 5, text_h + 5)
                cv2.rectangle(display_img, (x, text_y - text_h - 2), (x + text_w, text_y + baseline - 2), color, -1)
                cv2.putText(display_img, label, (x, text_y), font, 0.5, (255, 255, 255), 1)
        return display_img

    def draw_yolo_detections(
        self,
        image: np.ndarray,
        detections: List[Tuple[int, int, int, int, float, int, str]],
        color: Tuple[int, int, int] = (0, 255, 255),
    ) -> np.ndarray:
        display_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image.copy()
        for det in detections:
            x1, y1, x2, y2, conf = det[:5]
            cls_name = str(det[6]) if len(det) >= 7 else ""
            cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
            label = f"YOLO[{cls_name}] {conf:.2f}" if cls_name else f"YOLO {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_w, text_h), baseline = cv2.getTextSize(label, font, 0.5, 1)
            text_y = max(y1 - 5, text_h + 5)
            cv2.rectangle(display_img, (x1, text_y - text_h - 2), (x1 + text_w, text_y + baseline - 2), color, -1)
            cv2.putText(display_img, label, (x1, text_y), font, 0.5, (0, 0, 0), 1)
        return display_img

    def get_save_dir(self) -> str:
        """
        获取保存目录。
        如果指定了 save_dir，就使用它；否则，就创建一个默认的目录（runs/predict1、runs/predict2 等）。
        """
        if self.save_dir:
            target_dir = self.save_dir
            os.makedirs(os.path.join(target_dir, "visualization"), exist_ok=True)
            return target_dir
        os.makedirs("runs", exist_ok=True)
        idx = 1
        while True:
            target_dir = os.path.join("runs", f"predict{idx}")
            if not os.path.exists(target_dir):
                os.makedirs(os.path.join(target_dir, "visualization"), exist_ok=True)
                return target_dir
            idx += 1

    def save_image(self, image: np.ndarray, src_path: str, target_dir: str) -> None:
        name = Path(src_path).stem
        ext = Path(src_path).suffix or ".png"
        vis_dir = os.path.join(target_dir, "visualization")
        os.makedirs(vis_dir, exist_ok=True)
        save_path = os.path.join(vis_dir, f"{name}{ext}")
        ok, encoded = cv2.imencode(ext, image)
        if ok:
            with open(save_path, "wb") as f:
                f.write(encoded.tobytes())

    def save_csv(self, rows: List[Dict[str, Any]], src_path: str, target_dir: str) -> None:
        if not rows:
            return
        csv_path = os.path.join(target_dir, "result.csv")
        file_exists = os.path.exists(csv_path)
        headers = [
            "File Name",
            "Barcode Type",
            "Content",
            "Rect (x,y,w,h)",
            "Total Time(ms)",
            "Read Time(ms)",
            "Preprocess Time(ms)",
            "Preprocess Detector Time(ms)",
            "Preprocess Decoder Time(ms)",
            "Detect Time(ms)",
            "YOLO Detect Time(ms)",
            "ZXing Detect Time(ms)",
        ]
        with open(csv_path, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not file_exists:
                writer.writeheader()
            filename = os.path.basename(src_path)
            for row in rows:
                ts = row.get("time_stats", {})
                writer.writerow(
                    {
                        "File Name": filename,
                        "Barcode Type": row.get("type", ""),
                        "Content": row.get("data", ""),
                        "Rect (x,y,w,h)": str(row.get("rect", "")),
                        "Total Time(ms)": ts.get("total_ms", ""),
                        "Read Time(ms)": ts.get("read_img_ms", ""),
                        "Preprocess Time(ms)": ts.get("preprocess_ms", ""),
                        "Preprocess Detector Time(ms)": ts.get("preprocess_detector_ms", ""),
                        "Preprocess Decoder Time(ms)": ts.get("preprocess_decoder_ms", ""),
                        "Detect Time(ms)": ts.get("detect_ms", ""),
                        "YOLO Detect Time(ms)": ts.get("yolo_detect_ms", ""),
                        "ZXing Detect Time(ms)": ts.get("zxing_detect_ms", ""),
                    }
                )

    def save_yolo_csv(
        self,
        detections: List[Tuple[int, int, int, int, float, int, str]],
        src_path: str,
        target_dir: str,
        time_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        csv_path = os.path.join(target_dir, "yolo_detections.csv")
        file_exists = os.path.exists(csv_path)
        headers = [
            "File Name",
            "YOLO Class",
            "YOLO Class ID",
            "YOLO Confidence",
            "Rect (x1,y1,x2,y2)",
            "Total Time(ms)",
            "Read Time(ms)",
            "Preprocess Time(ms)",
            "Preprocess Detector Time(ms)",
            "Preprocess Decoder Time(ms)",
            "Detect Time(ms)",
            "YOLO Detect Time(ms)",
            "ZXing Detect Time(ms)",
        ]
        with open(csv_path, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not file_exists:
                writer.writeheader()
            filename = os.path.basename(src_path)
            ts = time_stats or {}
            if not detections:
                writer.writerow(
                    {
                        "File Name": filename,
                        "YOLO Class": "",
                        "YOLO Class ID": "",
                        "YOLO Confidence": "",
                        "Rect (x1,y1,x2,y2)": "",
                        "Total Time(ms)": ts.get("total_ms", ""),
                        "Read Time(ms)": ts.get("read_img_ms", ""),
                        "Preprocess Time(ms)": ts.get("preprocess_ms", ""),
                        "Preprocess Detector Time(ms)": ts.get("preprocess_detector_ms", ""),
                        "Preprocess Decoder Time(ms)": ts.get("preprocess_decoder_ms", ""),
                        "Detect Time(ms)": ts.get("detect_ms", ""),
                        "YOLO Detect Time(ms)": ts.get("yolo_detect_ms", ""),
                        "ZXing Detect Time(ms)": ts.get("zxing_detect_ms", ""),
                    }
                )
                return
            for det in detections:
                x1, y1, x2, y2, conf = det[:5]
                cls_id = int(det[5]) if len(det) >= 6 else -1
                cls_name = str(det[6]) if len(det) >= 7 else ""
                writer.writerow(
                    {
                        "File Name": filename,
                        "YOLO Class": cls_name,
                        "YOLO Class ID": cls_id,
                        "YOLO Confidence": round(float(conf), 4),
                        "Rect (x1,y1,x2,y2)": str([x1, y1, x2, y2]),
                        "Total Time(ms)": ts.get("total_ms", ""),
                        "Read Time(ms)": ts.get("read_img_ms", ""),
                        "Preprocess Time(ms)": ts.get("preprocess_ms", ""),
                        "Preprocess Detector Time(ms)": ts.get("preprocess_detector_ms", ""),
                        "Preprocess Decoder Time(ms)": ts.get("preprocess_decoder_ms", ""),
                        "Detect Time(ms)": ts.get("detect_ms", ""),
                        "YOLO Detect Time(ms)": ts.get("yolo_detect_ms", ""),
                        "ZXing Detect Time(ms)": ts.get("zxing_detect_ms", ""),
                    }
                )

    def _pick_color(self, code_type: str) -> Tuple[int, int, int]:
        if code_type == "DATA_MATRIX":
            return self.draw_color_dm
        if code_type == "QRCODE":
            return self.draw_color_qr
        return self.draw_color_other
