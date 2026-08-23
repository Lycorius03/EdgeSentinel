"""模块名: calibration.calibrate_red_hsv
功能: 用教师 HIGH 框采样红球/背景像素，网格搜索最优 HSV 红色阈值，写回 thresholds.yaml
所属系统: EdgeSentinel — Phase D 标定
创建日期: 2026-08-16
"""
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

_DEFAULT_GRID = {
    "h_half": [5, 8, 10, 12, 15],      # H 主区间半宽（OpenCV 0-180 刻度）
    "s_min": [60, 80, 100, 120, 140],  # S 下限
    "v_min": [40, 60, 80],             # V 下限
}
_SHRINK = 0.15        # 框内收缩比例（避免边缘背景混入正样本）
_MAX_PIXELS = 150000  # 每图采样上限
_SEED = 42


@dataclass
class BoxSource:
    # 一张图片与其 HIGH 级教师框（球像素采样区）
    image_path: str
    boxes: List[Tuple[float, float, float, float]]


def load_box_sources(labels_jsonl: str, images_dir: str,
                     min_teacher_conf: float = 0.75,
                     max_images: int = 200) -> List[BoxSource]:
    # 从 labels.jsonl 读教师框，只保留 teacher_conf >= min_teacher_conf 的框
    sources: List[BoxSource] = []
    with open(labels_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            boxes = [(b["bbox"][0], b["bbox"][1], b["bbox"][2], b["bbox"][3])
                     for b in rec.get("boxes", [])
                     if b.get("teacher_conf", 0.0) >= min_teacher_conf]
            if boxes:
                sources.append(BoxSource(
                    image_path=os.path.join(images_dir, rec["image"]), boxes=boxes))
            if len(sources) >= max_images:
                break
    return sources


def sample_pixels(sources: List[BoxSource],
                  max_pixels_per_image: int = _MAX_PIXELS,
                  seed: int = _SEED) -> Tuple[np.ndarray, np.ndarray]:
    # 框内收缩区域像素 = 正样本（球），框外像素 = 负样本（背景），子采样返回 BGR 数组
    rng = np.random.RandomState(seed)
    pos_list: List[np.ndarray] = []
    neg_list: List[np.ndarray] = []
    for src in sources:
        img = cv2.imread(src.image_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for (x1, y1, x2, y2) in src.boxes:
            bx1 = max(0, int(x1 + (x2 - x1) * _SHRINK))
            by1 = max(0, int(y1 + (y2 - y1) * _SHRINK))
            bx2 = min(w, int(x2 - (x2 - x1) * _SHRINK))
            by2 = min(h, int(y2 - (y2 - y1) * _SHRINK))
            if bx2 > bx1 and by2 > by1:
                mask[by1:by2, bx1:bx2] = 1
        pos_idx = np.argwhere(mask == 1)
        neg_idx = np.argwhere(mask == 0)
        if len(pos_idx) > 0:
            take = min(len(pos_idx), max_pixels_per_image // 2)
            pick = pos_idx[rng.choice(len(pos_idx), take, replace=False)]
            pos_list.append(img[pick[:, 0], pick[:, 1]])
        if len(neg_idx) > 0:
            take = min(len(neg_idx), max_pixels_per_image // 2)
            pick = neg_idx[rng.choice(len(neg_idx), take, replace=False)]
            neg_list.append(img[pick[:, 0], pick[:, 1]])
    pos = np.concatenate(pos_list, axis=0) if pos_list else np.zeros((0, 3), np.uint8)
    neg = np.concatenate(neg_list, axis=0) if neg_list else np.zeros((0, 3), np.uint8)
    return pos, neg


def _mask_f1(pos_hsv: np.ndarray, neg_hsv: np.ndarray,
             h_half: int, s_min: int, v_min: int) -> Tuple[float, float, float]:
    # 计算候选阈值的 (F1, precision, recall)（正=球像素，负=背景像素）
    h = pos_hsv[:, 0].astype(np.int16)
    s = pos_hsv[:, 1].astype(np.int16)
    v = pos_hsv[:, 2].astype(np.int16)
    pos_hit = ((h <= h_half) | (h >= 180 - h_half)) & (s >= s_min) & (v >= v_min)
    h = neg_hsv[:, 0].astype(np.int16)
    s = neg_hsv[:, 1].astype(np.int16)
    v = neg_hsv[:, 2].astype(np.int16)
    neg_hit = ((h <= h_half) | (h >= 180 - h_half)) & (s >= s_min) & (v >= v_min)
    tp = int(pos_hit.sum())
    fp = int(neg_hit.sum())
    fn = int((~pos_hit).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    if precision + recall == 0:
        return 0.0, precision, recall
    return 2.0 * precision * recall / (precision + recall), precision, recall


def calibrate_hsv(pos_bgr: np.ndarray, neg_bgr: np.ndarray,
                  grid: Optional[Dict[str, List[int]]] = None,
                  min_recall: float = 0.0) -> Dict[str, object]:
    # 网格搜索最大化 F1；min_recall>0 时在 recall 达标点中选 F1 最优（召回折中）
    g = grid if grid is not None else _DEFAULT_GRID
    if len(pos_bgr) == 0 or len(neg_bgr) == 0:
        return {"h_half": 10, "s_min": 100, "v_min": 60, "f1": 0.0,
                "precision": 0.0, "recall": 0.0, "ok": False}
    pos_hsv = cv2.cvtColor(pos_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    neg_hsv = cv2.cvtColor(neg_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    best: Dict[str, object] = {"f1": -1.0}
    for hh in g["h_half"]:
        for sm in g["s_min"]:
            for vm in g["v_min"]:
                f1, precision, recall = _mask_f1(pos_hsv, neg_hsv, hh, sm, vm)
                if min_recall > 0.0 and recall < min_recall:
                    continue
                if f1 > best["f1"]:
                    best = {"h_half": hh, "s_min": sm, "v_min": vm, "f1": float(f1),
                            "precision": float(precision), "recall": float(recall)}
    best["ok"] = bool(best["f1"] > 0.0)
    best.setdefault("precision", 0.0)
    best.setdefault("recall", 0.0)
    return best


def parse_real_frame_box(filename: str) -> Optional[Tuple[int, int, int, int]]:
    # 解析真机采集文件名 "f%03d_x_y_w_h_area.bmp" 得 blob 框 (x,y,w,h)
    import re

    m = re.match(r"f\d+_(\d+)_(\d+)_(\d+)_(\d+)(?:_\d+)?\.bmp$", filename)
    if not m:
        return None
    x, y, w, h = (int(v) for v in m.groups())
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def load_real_frame_sources(images_dir: str) -> List[BoxSource]:
    # 遍历目录 BMP，解析文件名 blob 框 → BoxSource（框转 x1y1x2y2 绝对坐标）
    sources: List[BoxSource] = []
    for name in sorted(os.listdir(images_dir)):
        if not name.lower().endswith(".bmp"):
            continue
        box = parse_real_frame_box(name)
        if box is None:
            continue
        x, y, w, h = box
        sources.append(BoxSource(image_path=os.path.join(images_dir, name),
                                 boxes=[(x, y, x + w, y + h)]))
    return sources


def calibrate_real_frames(images_dir: str, config_path: Optional[str] = None,
                          min_recall: float = 0.85,
                          grid: Optional[Dict[str, List[int]]] = None) -> Dict[str, object]:
    # 真机图像标定主入口：文件名框 → 采样球/背景像素 → F1 网格（recall 折中）
    sources = load_real_frame_sources(images_dir)
    if not sources:
        return {"ok": False, "sources": 0}
    pos, neg = sample_pixels(sources)
    best = calibrate_hsv(pos, neg, grid=grid, min_recall=min_recall)
    result = {"sources": len(sources), "pos_pixels": int(len(pos)),
              "neg_pixels": int(len(neg)), **best}
    if best["ok"] and config_path:
        result["cv_supplement"] = write_thresholds(config_path, best)
    return result


def thresholds_dict(best: Dict[str, object]) -> Dict[str, object]:
    # 最优阈值转 cv_supplement 配置段（OpenCV 0-180 刻度）
    hh = int(best["h_half"])
    return {
        "hsv_h_range_1": [0, hh],
        "hsv_h_range_2": [180 - hh, 180],
        "hsv_s_min": int(best["s_min"]),
        "hsv_v_min": int(best["v_min"]),
    }


def firmware_red_thresh(best: Dict[str, object]) -> List[Tuple[int, ...]]:
    # 输出 OpenMV find_blobs 双阈值（H 用 0-359 度刻度，S/V 用 0-255）
    hh = int(best["h_half"]) * 2
    sm = int(best["s_min"])
    vm = int(best["v_min"])
    return [(0, sm, vm, hh, 255, 255), (360 - hh, sm, vm, 360, 255, 255)]


def write_thresholds(config_path: str, best: Dict[str, object]) -> Dict[str, object]:
    # 写回 configs/thresholds.yaml 的 cv_supplement 节，返回写入内容
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cv_cfg = cfg.setdefault("cv_supplement", {})
    cv_cfg.update(thresholds_dict(best))
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return thresholds_dict(best)


def calibrate_and_save(labels_jsonl: str, images_dir: str,
                       config_path: str,
                       max_images: int = 200) -> Dict[str, object]:
    # 主入口：读教师框 -> 采样像素 -> 网格搜索 -> 写回 yaml，返回汇总
    sources = load_box_sources(labels_jsonl, images_dir, max_images=max_images)
    pos, neg = sample_pixels(sources)
    best = calibrate_hsv(pos, neg)
    result = {"sources": len(sources), "pos_pixels": int(len(pos)),
              "neg_pixels": int(len(neg)), **best}
    if best["ok"]:
        result["cv_supplement"] = write_thresholds(config_path, best)
        result["firmware_red_thresh"] = firmware_red_thresh(best)
    return result
