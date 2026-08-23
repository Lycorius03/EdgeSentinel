"""calibration.calibrate_red_hsv 单元测试：合成红球图上标定正确性、yaml 写回"""
import json
import os
import uuid

import cv2
import numpy as np
import pytest

from udcat.calibration.calibrate_red_hsv import (
    BoxSource,
    calibrate_and_save,
    calibrate_hsv,
    firmware_red_thresh,
    load_box_sources,
    sample_pixels,
    thresholds_dict,
    write_thresholds,
)


def _tmpdir(name):
    # 自管临时目录（沙箱内 pytest tmp_path 不可用）
    root = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".tmp", "tests"))
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, name + "_" + uuid.uuid4().hex[:8])
    os.makedirs(path)
    return path


def _make_red_target(size=240, half=40, bg=128):
    # 灰色背景上的红色矩形（颜色标定只关心色彩不关心形状），返回 BGR 图
    img = np.full((size, size, 3), bg, np.uint8)
    img[size // 2 - half:size // 2 + half, size // 2 - half:size // 2 + half] = (40, 40, 220)
    return img


def test_calibrate_hsv_finds_red():
    # 合成红球 vs 灰背景：最优阈值应召回球像素且不召回背景
    img = _make_red_target()
    pos = img[img[:, :, 2] > 150].reshape(-1, 3)
    neg = img[img[:, :, 2] <= 150].reshape(-1, 3)
    best = calibrate_hsv(pos, neg)
    assert best["ok"]
    assert best["f1"] > 0.95
    assert best["s_min"] >= 60


def test_thresholds_dict_and_firmware():
    # 阈值换算：OpenCV 双区间 + OpenMV 双阈值（360 度刻度）
    best = {"h_half": 10, "s_min": 100, "v_min": 60, "f1": 0.9, "ok": True}
    td = thresholds_dict(best)
    assert td == {"hsv_h_range_1": [0, 10], "hsv_h_range_2": [170, 180],
                  "hsv_s_min": 100, "hsv_v_min": 60}
    ft = firmware_red_thresh(best)
    assert ft == [(0, 100, 60, 20, 255, 255), (340, 100, 60, 360, 255, 255)]


def test_write_thresholds_roundtrip(tmp_path=None):
    # yaml 写回后再读出一致
    root = _tmpdir("yaml")
    cfg_path = os.path.join(root, "thresholds.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write("cv_supplement:\n  mode: color\n  hsv_s_min: 40\n")
    best = {"h_half": 8, "s_min": 110, "v_min": 55, "f1": 0.88, "ok": True}
    written = write_thresholds(cfg_path, best)
    import yaml as _yaml
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = _yaml.safe_load(f)
    assert cfg["cv_supplement"]["hsv_h_range_1"] == [0, 8]
    assert cfg["cv_supplement"]["hsv_s_min"] == 110
    assert written["hsv_v_min"] == 55


def test_calibrate_and_save_synthetic():
    # 端到端：合成 labels.jsonl -> 标定 -> yaml 写回
    root = _tmpdir("e2e")
    img = _make_red_target(half=28)
    img_path = os.path.join(root, "ball.png")
    cv2.imwrite(img_path, img)
    rec = {"image": "ball.png", "scene": "s",
           "boxes": [{"bbox": [80, 80, 160, 160], "teacher_conf": 0.9,
                      "color_score": 0.0, "shape_score": 0.0,
                      "pseudo_weight": 0.0, "label_source": "RTDETR",
                      "quality_level": "HIGH"}]}
    with open(os.path.join(root, "labels.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    cfg_path = os.path.join(root, "thresholds.yaml")
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write("cv_supplement:\n  mode: color\n")
    result = calibrate_and_save(os.path.join(root, "labels.jsonl"), root, cfg_path)
    assert result["sources"] == 1
    assert result["pos_pixels"] >= 1
    assert result["f1"] > 0.9
    assert result["cv_supplement"]["hsv_s_min"] >= 60
    assert len(result["firmware_red_thresh"]) == 2


def test_load_box_sources_filters_conf():
    # 只取 teacher_conf 达标的框
    root = _tmpdir("load")
    with open(os.path.join(root, "labels.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"image": "a.jpg", "scene": "s", "boxes": [
            {"bbox": [0, 0, 10, 10], "teacher_conf": 0.9},
            {"bbox": [0, 0, 5, 5], "teacher_conf": 0.4},
        ]}) + "\n")
    sources = load_box_sources(os.path.join(root, "labels.jsonl"), root,
                               min_teacher_conf=0.75)
    assert len(sources) == 1
    assert len(sources[0].boxes) == 1


def test_calibrate_hsv_min_recall_selects_compromise():
    # F1 最优在低召回点（s_min=140 拒低饱和球像素但拒更多背景），
    # min_recall 约束应在 recall 达标点中选 F1 最优（放宽召回换更高可用性）
    # 球: 高饱和红(S≈199)×600 + 低饱和红(S≈110)×200；背景: 中饱和红物(S≈129)×1500 + 灰×500。
    # BGR 构造 (G=B → H=0 全在红区，仅 S 轴可分)。
    pos = np.vstack([np.tile(np.array([44, 44, 200], np.uint8), (600, 1)),
                     np.tile(np.array([114, 114, 200], np.uint8), (200, 1))])
    neg = np.vstack([np.tile(np.array([74, 74, 150], np.uint8), (1500, 1)),
                     np.tile(np.array([128, 128, 128], np.uint8), (500, 1))])
    raw = calibrate_hsv(pos, neg)
    comp = calibrate_hsv(pos, neg, min_recall=0.9)
    assert raw["ok"] and comp["ok"]
    # 无约束 F1 最优在低召回端（s_min 高）
    assert raw["s_min"] >= comp["s_min"]
    assert comp["recall"] >= 0.9
    assert raw["recall"] < 0.9


def test_parse_real_frame_box():
    # 解析真机采集文件名 "f000_x_y_w_h_area.bmp" 得 blob 框
    from udcat.calibration.calibrate_red_hsv import parse_real_frame_box
    assert parse_real_frame_box("f012_110_111_82_79_6478.bmp") == (110, 111, 82, 79)
    assert parse_real_frame_box("not_a_box.bmp") is None
    assert parse_real_frame_box("f000_1_2_3.bmp") is None


def test_load_real_frame_sources_and_calibrate():
    # 端到端：合成真机图像（红球 + 背景红物）+ 文件名框 → 标定出能区分球的阈值
    from udcat.calibration.calibrate_red_hsv import (
        calibrate_real_frames, load_real_frame_sources)
    root = _tmpdir("realcal")
    # 图 1: 灰背景 + 中央高饱和红球
    img1 = _make_red_target(half=30)
    cv2.imwrite(os.path.join(root, "f000_80_80_80_80_3600.bmp"), img1)
    # 图 2: 灰背景 + 中央红球 + 角落背景红物（同色干扰）
    img2 = np.full((240, 240, 3), 128, np.uint8)
    img2[100:140, 120:160] = (40, 40, 220)   # 中央球（正样本）
    img2[40:70, 40:70] = (40, 40, 220)       # 角落红物（背景干扰）
    cv2.imwrite(os.path.join(root, "f001_120_100_40_40_1600.bmp"), img2)
    sources = load_real_frame_sources(root)
    assert len(sources) == 2
    # blob 框 (x,y,w,h) 转 BoxSource (x1,y1,x2,y2)
    assert sources[0].boxes == [(80, 80, 160, 160)]
    result = calibrate_real_frames(root, min_recall=0.85)
    assert result["ok"]
    assert result["sources"] == 2
    assert result["f1"] > 0.3
    assert 40 <= result["s_min"] <= 160
