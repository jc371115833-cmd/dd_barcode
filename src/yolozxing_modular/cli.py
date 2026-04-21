
import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from yolozxing_modular.config.loader import load_config
from yolozxing_modular.core.orchestrator import Orchestrator
from yolozxing_modular.core.registry import decoder_registry, detector_registry
from yolozxing_modular.decoders.zxing_decoder import ZxingDecoder
from yolozxing_modular.detectors.yolo_detector import YoloDetector
from yolozxing_modular.output import SummaryReporter, Visualizer


def _register_builtin_plugins() -> None:
    detector_registry.register("yolo", lambda params=None: YoloDetector(params=params))
    decoder_registry.register("zxing", lambda params=None: ZxingDecoder(params=params))


def _imread_unicode(image_path: str) -> np.ndarray:
    file_bytes = np.fromfile(os.fspath(image_path), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"图片读取失败: {image_path}")
    return img


def _iter_image_files(source: str) -> List[str]:
    p = Path(source)
    if p.is_file():
        return [str(p)]
    if p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        return [str(x) for x in sorted(p.iterdir()) if x.is_file() and x.suffix.lower() in exts]
    return []


def _to_row_items(decodes: List[Any], time_stats: Dict[str, float]) -> List[Dict[str, Any]]:
    if not decodes:
        return [{"type": "", "data": "", "rect": "", "time_stats": dict(time_stats)}]
    rows: List[Dict[str, Any]] = []
    for item in decodes:
        rows.append(
            {
                "type": item.code_type,
                "data": item.text,
                "rect": list(item.bbox) if item.bbox else "",
                "time_stats": dict(time_stats),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="modular detect/decode pipeline")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    args = parser.parse_args()

    _register_builtin_plugins()
    cfg = load_config(args.config)
    orchestrator = Orchestrator(cfg)
    if cfg.mode != "decode_only":
        out = orchestrator.run(image=None)
        print(
            json.dumps(
                {"mode": cfg.mode, "detections": len(out.detections), "decodes": len(out.decodes), "stats": out.stats},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    files = _iter_image_files(cfg.input.source)
    if not files:
        raise FileNotFoundError(f"未找到可处理输入: {cfg.input.source}")

    visualizer = Visualizer(draw_text=cfg.output.show or True, save_dir=cfg.output.save_dir)
    summary = SummaryReporter()
    target_dir = visualizer.get_save_dir() if cfg.output.save else None

    all_decode_count = 0
    for fp in files:
        t0 = time.perf_counter()
        img = _imread_unicode(fp)
        read_ms = round((time.perf_counter() - t0) * 1000, 2)

        out = orchestrator.run(image=img)
        stats = dict(out.stats)
        stats["read_img_ms"] = read_ms
        stats["total_ms"] = round(read_ms + stats.get("total_ms", 0.0), 2)
        stats["zxing_detect_ms"] = stats.get("detect_ms", 0.0)
        stats["yolo_detect_ms"] = 0.0

        rows = _to_row_items(out.decodes, stats)
        all_decode_count += len([r for r in rows if r.get("data")])

        vis_img = visualizer.draw(img, out.decodes)
        if cfg.output.show:
            cv2.imshow("Barcode Result", vis_img)
            cv2.waitKey(1)
        if cfg.output.save and target_dir:
            visualizer.save_image(vis_img, fp, target_dir)
            if cfg.output.save_csv:
                visualizer.save_csv(rows, fp, target_dir)

    if cfg.output.show:
        cv2.destroyAllWindows()
    if cfg.output.save and cfg.output.save_csv and cfg.output.save_summary and target_dir:
        summary.write_from_csv(
            target_dir=target_dir,
            source=cfg.input.source,
            save=cfg.output.save,
            show=cfg.output.show,
            verbose=cfg.runtime.verbose,
        )

    print(
        json.dumps(
            {
                "mode": cfg.mode,
                "images": len(files),
                "decodes": all_decode_count,
                "save_dir": target_dir,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
