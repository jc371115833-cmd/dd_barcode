import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from yolozxing_modular.core.entities import DecodeResult


class Visualizer:
    def __init__(self, draw_text: bool = True, save_dir: Optional[str] = None) -> None:
        self.draw_text = draw_text
        self.save_dir = save_dir
        self.draw_color_dm = (255, 0, 0)
        self.draw_color_qr = (0, 0, 255)
        self.draw_color_other = (0, 255, 0)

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

    def get_save_dir(self) -> str:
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
