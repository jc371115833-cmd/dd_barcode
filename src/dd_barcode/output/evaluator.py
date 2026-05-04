"""检测指标评估器，用于手动计算 mAP、Precision、Recall 及生成曲线。"""

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from dd_barcode.core.entities import Detection


class DetectionEvaluator:
    """YOLO 格式目标检测结果评估器。"""

    def __init__(self, save_dir: str):
        self.save_dir = Path(save_dir) if save_dir else Path(".")
        self.predictions = []  # List of tuples (img_id, pred_boxes, pred_scores, pred_classes)
        self.ground_truths = []  # List of tuples (img_id, gt_boxes, gt_classes)
        self.img_shapes = {}  # img_id -> (h, w)
        self.class_names = {}  # cls_id -> cls_name
        self.has_gt = False

    def add_image_result(self, image_path: str, detections: List[Detection], img_shape: Tuple[int, int]):
        """收集单张图片的预测结果并尝试加载对应的 GT 标签。"""
        img_p = Path(image_path)
        img_id = img_p.stem
        self.img_shapes[img_id] = img_shape
        
        # 提取预测
        pred_boxes = []
        pred_scores = []
        pred_classes = []
        for det in detections:
            x, y, w, h = det.bbox
            pred_boxes.append([x, y, x + w, y + h])
            pred_scores.append(det.score or 0.0)
            pred_classes.append(det.class_id)
            if det.class_id not in self.class_names and det.class_name:
                self.class_names[det.class_id] = det.class_name
                
        self.predictions.append((
            img_id, 
            np.array(pred_boxes, dtype=np.float32).reshape(-1, 4), 
            np.array(pred_scores, dtype=np.float32), 
            np.array(pred_classes, dtype=int)
        ))
        
        # 尝试寻找 GT 标签 (YOLO 格式: 同级目录，或 ../labels/目录)
        label_paths = [
            img_p.parent / f"{img_id}.txt",
            img_p.parent.parent / "labels" / f"{img_id}.txt",
            img_p.parent.parent / "labels" / img_p.parent.name / f"{img_id}.txt"
        ]
        
        gt_boxes = []
        gt_classes = []
        for lp in label_paths:
            if lp.exists():
                self.has_gt = True
                with open(lp, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            xc, yc, nw, nh = map(float, parts[1:5])
                            
                            # 转换为绝对坐标 xyxy
                            h_img, w_img = img_shape[:2]
                            w_abs = nw * w_img
                            h_abs = nh * h_img
                            x1 = (xc * w_img) - (w_abs / 2.0)
                            y1 = (yc * h_img) - (h_abs / 2.0)
                            x2 = x1 + w_abs
                            y2 = y1 + h_abs
                            
                            gt_boxes.append([x1, y1, x2, y2])
                            gt_classes.append(cls_id)
                break
                
        self.ground_truths.append((
            img_id, 
            np.array(gt_boxes, dtype=np.float32).reshape(-1, 4), 
            np.array(gt_classes, dtype=int)
        ))

    def evaluate(self) -> Dict[str, float]:
        """执行评估计算并生成曲线。"""
        if not self.has_gt:
            return {}
            
        print("[INFO] 发现 GT 标签，正在计算检测指标 (mAP, Precision, Recall) 并生成曲线...")
        
        try:
            from ultralytics.utils.metrics import ap_per_class, box_iou
            import torch
        except ImportError:
            print("[WARNING] 无法导入 ultralytics 指标模块，跳过评估。")
            return {}

        iou_thresholds = np.linspace(0.5, 0.95, 10)
        
        all_tp = []
        all_conf = []
        all_pred_cls = []
        all_target_cls = []
        
        for (img_id, p_boxes, p_scores, p_cls), (_, g_boxes, g_cls) in zip(self.predictions, self.ground_truths):
            all_target_cls.extend(g_cls)
            
            if len(p_boxes) == 0:
                continue
                
            all_conf.extend(p_scores)
            all_pred_cls.extend(p_cls)
            
            if len(g_boxes) == 0:
                all_tp.append(np.zeros((len(p_boxes), len(iou_thresholds)), dtype=bool))
                continue
                
            # 计算 IoU
            ious = box_iou(torch.tensor(p_boxes), torch.tensor(g_boxes)).numpy()
            correct_class = p_cls[:, None] == g_cls[None, :]
            ious = ious * correct_class
            
            # 按置信度降序匹配
            sort_idx = np.argsort(-p_scores)
            
            tp = np.zeros((len(p_boxes), len(iou_thresholds)), dtype=bool)
            
            for i, iou_thresh in enumerate(iou_thresholds):
                matched_gts = set()
                for p_idx in sort_idx:
                    max_iou = 0.0
                    best_gt = -1
                    for g_idx in range(len(g_boxes)):
                        if g_idx in matched_gts:
                            continue
                        if ious[p_idx, g_idx] > max_iou:
                            max_iou = ious[p_idx, g_idx]
                            best_gt = g_idx
                    if max_iou >= iou_thresh:
                        tp[p_idx, i] = True
                        matched_gts.add(best_gt)
            all_tp.append(tp)
            
        if not all_tp:
            return {}
            
        tp_cat = np.concatenate(all_tp, axis=0)
        conf_cat = np.array(all_conf)
        pred_cls_cat = np.array(all_pred_cls)
        target_cls_cat = np.array(all_target_cls)
        
        if len(self.class_names) == 0:
            unique_classes = np.unique(np.concatenate([target_cls_cat, pred_cls_cat]))
            names = {int(c): str(c) for c in unique_classes}
        else:
            names = self.class_names
            
        # 确保保存目录存在
        os.makedirs(self.save_dir, exist_ok=True)

        # 调用 ultralytics 的官方评估函数
        res = ap_per_class(
            tp_cat, conf_cat, pred_cls_cat, target_cls_cat,
            plot=True, save_dir=self.save_dir, names=names
        )
        
        # res 的返回值为: tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values
        if len(res) >= 6:
            p, r, ap = res[2], res[3], res[5]
            
            # ap 形状为 (num_classes, 10)
            ap50 = ap[:, 0]
            
            # 提取标量结果
            results = {
                "mAP50": float(ap50.mean()),
                "mAP50-95": float(ap.mean()),
                "Precision": float(p.mean()),
                "Recall": float(r.mean()),
            }
            return results
        return {}
