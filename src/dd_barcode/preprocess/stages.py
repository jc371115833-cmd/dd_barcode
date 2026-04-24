from typing import Any

import cv2
import numpy as np


def _coalesce(value, default):
    return default if value is None else value


def preprocess_grayscale(image: Any, enabled: bool) -> Any:
    if image is None or not enabled:
        return image
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def preprocess_enhance_contrast(image: Any, enabled: bool, clip_limit: float = 2.0, tile_grid_size: int = 8) -> Any:
    if image is None or not enabled:
        return image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    tile = max(1, int(tile_grid_size))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile, tile))
    return clahe.apply(gray)


def preprocess_denoise(
    image: Any,
    method: str,
    gaussian_kernel_size: int = 3,
    median_kernel_size: int = 3,
) -> Any:
    if image is None:
        return image
    method = (method or "none").lower()
    gk = max(1, int(gaussian_kernel_size))
    mk = max(1, int(median_kernel_size))
    if gk % 2 == 0:
        gk += 1
    if mk % 2 == 0:
        mk += 1
    if method == "gaussian":
        return cv2.GaussianBlur(image, (gk, gk), 0)
    if method == "median":
        return cv2.medianBlur(image, mk)
    return image


def preprocess_binarize(image: Any, method: str, adaptive_block_size: int = 31, adaptive_c: int = 5) -> Any:
    if image is None:
        return image
    method = (method or "none").lower()
    if method == "none":
        return image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out
    if method == "adaptive":
        block = max(3, int(adaptive_block_size))
        if block % 2 == 0:
            block += 1
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block,
            int(adaptive_c),
        )
    return image


def preprocess_morphology(image: Any, method: str, kernel_size: int = 3) -> Any:
    if image is None:
        return image
    method = (method or "none").lower()
    if method == "none":
        return image
    k = max(1, int(kernel_size))
    kernel = np.ones((k, k), dtype=np.uint8)
    if method == "open":
        return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    if method == "close":
        return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)
    return image


def preprocess_deskew(image: Any, enabled: bool) -> Any:
    if image is None or not enabled:
        return image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    coords = np.column_stack(np.where(gray > 0))
    if coords.size == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _save_step_image(image: Any, save_ctx: dict, prefix: str, step_name: str) -> None:
    if not save_ctx or not save_ctx.get("save_preprocess_steps"):
        return
    if image is None:
        return
    target_dir = save_ctx.get("target_dir")
    file_name = save_ctx.get("file_name", "unknown.jpg")
    if not target_dir:
        return
    import os
    from pathlib import Path
    step_dir = os.path.join(target_dir, "preprocess_steps")
    os.makedirs(step_dir, exist_ok=True)
    
    stem = Path(file_name).stem
    ext = Path(file_name).suffix or ".jpg"
    save_path = os.path.join(step_dir, f"{stem}_{prefix}_{step_name}{ext}")
    ok, encoded = cv2.imencode(ext, image)
    if ok:
        with open(save_path, "wb") as f:
            f.write(encoded.tobytes())


def _run_common_pipeline(
    image: Any,
    grayscale: bool,
    enhance_contrast: bool,
    clahe_clip_limit: float,
    clahe_tile_grid_size: int,
    denoise: str,
    gaussian_kernel_size: int,
    median_kernel_size: int,
    binarize: str,
    adaptive_block_size: int,
    adaptive_c: int,
    morphology: str,
    morphology_kernel_size: int,
    deskew: bool,
    save_ctx: dict = None,
    prefix: str = "pre",
) -> Any:
    out = image
    step_idx = 1

    if grayscale:
        out = preprocess_grayscale(out, grayscale)
        _save_step_image(out, save_ctx, prefix, f"{step_idx}_gray")
        step_idx += 1
    if enhance_contrast:
        out = preprocess_enhance_contrast(out, enhance_contrast, clahe_clip_limit, clahe_tile_grid_size)
        _save_step_image(out, save_ctx, prefix, f"{step_idx}_clahe")
        step_idx += 1
    if denoise and denoise.lower() != "none":
        out = preprocess_denoise(out, denoise, gaussian_kernel_size, median_kernel_size)
        _save_step_image(out, save_ctx, prefix, f"{step_idx}_denoise_{denoise}")
        step_idx += 1
    if binarize and binarize.lower() != "none":
        out = preprocess_binarize(out, binarize, adaptive_block_size, adaptive_c)
        _save_step_image(out, save_ctx, prefix, f"{step_idx}_binarize_{binarize}")
        step_idx += 1
    if morphology and morphology.lower() != "none":
        out = preprocess_morphology(out, morphology, morphology_kernel_size)
        _save_step_image(out, save_ctx, prefix, f"{step_idx}_morphology_{morphology}")
        step_idx += 1
    if deskew:
        out = preprocess_deskew(out, deskew)
        _save_step_image(out, save_ctx, prefix, f"{step_idx}_deskew")
        step_idx += 1

    return out


def run_detector_preprocess(image: Any, cfg: Any, save_ctx: dict = None) -> Any:
    return _run_common_pipeline(
        image=image,
        grayscale=bool(getattr(cfg, "grayscale", False)),
        enhance_contrast=bool(getattr(cfg, "enhance_contrast", False)),
        clahe_clip_limit=float(getattr(cfg, "clahe_clip_limit", 2.0)),
        clahe_tile_grid_size=int(getattr(cfg, "clahe_tile_grid_size", 8)),
        denoise=str(getattr(cfg, "denoise", "none")),
        gaussian_kernel_size=int(getattr(cfg, "gaussian_kernel_size", 3)),
        median_kernel_size=int(getattr(cfg, "median_kernel_size", 3)),
        binarize=str(getattr(cfg, "binarize", "none")),
        adaptive_block_size=int(getattr(cfg, "adaptive_block_size", 31)),
        adaptive_c=int(getattr(cfg, "adaptive_c", 5)),
        morphology=str(getattr(cfg, "morphology", "none")),
        morphology_kernel_size=int(getattr(cfg, "morphology_kernel_size", 3)),
        deskew=bool(getattr(cfg, "deskew", False)),
        save_ctx=save_ctx,
        prefix="det",   # 检测步骤前缀
    )


def run_decoder_preprocess(image: Any, cfg: Any, save_ctx: dict = None) -> Any:
    if not bool(getattr(cfg, "enabled", True)):
        return image
    return _run_common_pipeline(
        image=image,
        grayscale=bool(_coalesce(getattr(cfg, "grayscale", None), False)),
        enhance_contrast=bool(_coalesce(getattr(cfg, "enhance_contrast", None), False)),
        clahe_clip_limit=float(_coalesce(getattr(cfg, "clahe_clip_limit", None), 2.0)),
        clahe_tile_grid_size=int(_coalesce(getattr(cfg, "clahe_tile_grid_size", None), 8)),
        denoise=str(_coalesce(getattr(cfg, "denoise", None), "none")),
        gaussian_kernel_size=int(_coalesce(getattr(cfg, "gaussian_kernel_size", None), 3)),
        median_kernel_size=int(_coalesce(getattr(cfg, "median_kernel_size", None), 3)),
        binarize=str(_coalesce(getattr(cfg, "binarize", None), "none")),
        adaptive_block_size=int(_coalesce(getattr(cfg, "adaptive_block_size", None), 31)),
        adaptive_c=int(_coalesce(getattr(cfg, "adaptive_c", None), 5)),
        morphology=str(_coalesce(getattr(cfg, "morphology", None), "none")),
        morphology_kernel_size=int(_coalesce(getattr(cfg, "morphology_kernel_size", None), 3)),
        deskew=bool(_coalesce(getattr(cfg, "deskew", None), False)),
        save_ctx=save_ctx,
        prefix="dec",
    )
