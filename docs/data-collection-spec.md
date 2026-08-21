# Data Collection Specification -- EdgeSentinel

> 级别: 强制执行 | 最后更新: 2026-07-21

---

## 0. 总则

本文档是 EdgeSentinel 项目的**强制性**技术规范。所有模块的 Python 脚本**必须**按本文档要求实现数据采集与日志记录功能，以下两种情况**零容忍**:

1. 任何模块未实现本文档规定的数据采集接口即提交代码
2. 实验运行后无法从日志中复现完整的数据分析

数据采集分为两层:

- **终端输出**: 每帧一行，简洁摘要，供实时监控
- **文件日志**: 结构化全量数据，供离线分析与论文图表
- **主存储格式**: CSV（每帧一行，字段为列，方便 Excel/Pandas 直接分析）
- **辅助存储格式**: JSONL（每帧一行 JSON，保留嵌套结构作为 CSV 的补充备份）

---

## 1. 终端输出规范

每个处理帧输出 **一行**，格式固定，禁止超过终端宽度（80字符）:

```text
[Frame 0001234] FPS:29.8 | conf:0.87 u:0.12 area:3421 | KF_ok FSM:TRACK | final:0.81 R1:ok R3:0.7 R4:0.5
```

字段说明（按顺序，不可省略）:

- `Frame`: 帧序号，7位补零
- `FPS`: 瞬时帧率，保留1位小数
- `conf`: 检测器原始置信度 [0,1]，保留2位
- `u`: 不确定性分数 [0,1]，保留2位
- `area`: 估计目标面积（像素数），整数
- `KF_ok` 或 `KF_div`: 卡尔曼滤波数值稳定性标志
- `FSM`: 当前状态机状态缩写
- `final`: 融合后最终置信度，保留2位
- `R1`: `ok` 或 `HARD`（硬性否决）
- `R3`: 归一化R3鲁棒性值，保留1位
- `R4`: 归一化R4鲁棒性值，保留1位

---

## 2. 文件日志格式

主存储格式为 CSV，辅助存储为 JSONL。两种格式必须**同时生成**，文件命名一致、仅扩展名不同。

### 2.0 主格式: CSV

每帧一行，所有数值字段展开为平铺列（嵌套字段用下划线连接）。文件写入 `logs/<timestamp>/frame_log.csv`。

CSV 列名与 JSONL 字段路径的映射规则：将 JSON 嵌套路径用下划线连接。例如 JSON 中 `perception.inference_time_ms` 对应 CSV 列 `perception_inference_time_ms`。`symbolization.sigma_t` 等枚举值展开为独立字符串列。

CSV 首行为列名头。写入时机：每处理完一帧立即追加一行（不积攒内存）。

### 2.1 辅助格式: JSONL

每帧产生一条 JSON 记录，写入 `logs/<timestamp>/frame_log.jsonl`。与 CSV 同一帧的数据必须完全一致。

### 2.2 帧元数据

```json
{
  "frame_index": 1234,
  "timestamp_unix": 1753132800.123456,
  "timestamp_relative_ms": 41234.5,
  "dataset_split": "kitti_calibration",
  "sequence_name": "0001",
  "ground_truth_available": true,
  "ground_truth_cx": 156,
  "ground_truth_cy": 89,
  "ground_truth_area": 3200
}
```

### 2.3 感知前端

```json
{
  "perception": {
    "backend": "styoloxn",
    "inference_time_ms": 3.45,
    "heatmap_shape": [32, 32],
    "heatmap_max_value": 0.923,
    "heatmap_mean_value": 0.034,
    "heatmap_std_value": 0.087,
    "center_cx": 158,
    "center_cy": 91,
    "detector_confidence": 0.87,
    "subpixel_offset_cx": 0.3,
    "subpixel_offset_cy": -0.1,
    "peak_neighbors_count": 3,
    "peak_is_unique": true,
    "peak_margin_to_second": 0.45
  }
}
```

### 2.3 经典CV补足

```json
{
  "cv_supplement": {
    "enabled": true,
    "mode": "color_hsv",
    "processing_time_ms": 1.23,
    "roi_x": 138,
    "roi_y": 71,
    "roi_w": 40,
    "roi_h": 40,
    "hsv_mask_ratio": 0.72,
    "hsv_h_median": 2.3,
    "hsv_s_mean": 0.61,
    "hsv_v_mean": 0.58,
    "contour_count": 2,
    "largest_contour_area_px": 3421,
    "largest_contour_perimeter_px": 234,
    "largest_contour_circularity": 0.78,
    "largest_contour_centroid_cx": 158,
    "largest_contour_centroid_cy": 90,
    "morph_open_kernel": 3,
    "morph_close_kernel": 5,
    "estimated_area_px": 3421
  }
}
```

### 2.4 不确定性提取

```json
{
  "uncertainty": {
    "u_t": 0.12,
    "window_size": 5,
    "sharpness_raw": 0.78,
    "entropy_raw": 0.56,
    "entropy_normalized": 0.34,
    "heatmap_patch_min": 0.02,
    "heatmap_patch_max": 0.92,
    "heatmap_patch_mean": 0.15,
    "heatmap_patch_std": 0.22
  }
}
```

### 2.5 自适应卡尔曼滤波

```json
{
  "kalman": {
    "state_x": [158.3, 90.7, 2.1, -0.3],
    "state_labels": ["cx", "cy", "vx", "vy"],
    "covariance_diag": [4.2, 3.8, 1.5, 1.3],
    "covariance_trace": 10.8,
    "covariance_condition_number": 12.3,
    "innovation_raw": [0.3, -0.7],
    "innovation_covariance_diag": [5.1, 4.9],
    "nis_scalar": 1.23,
    "nis_window_size": 20,
    "nis_window_mean": 1.05,
    "nis_window_std": 0.42,
    "nis_in_bounds": true,
    "innovation_mean_window": [0.02, -0.01],
    "innovation_whiteness_ok": true,
    "kalman_gain_norm": 0.34,
    "R_base": 5.0,
    "R_adapted": [5.6, 5.6],
    "k_R": 1.0,
    "Q_diag": [0.1, 0.1, 0.5, 0.5],
    "numerical_stability_ok": true,
    "near_singular_warning": false,
    "predict_time_ms": 0.05,
    "update_time_ms": 0.08
  }
}
```

### 2.6 自适应视觉伺服增益

```json
{
  "visual_servo": {
    "K_base": 1.0,
    "K_gain": 0.74,
    "u_t_input": 0.12,
    "area_current": 3421,
    "area_ref": 5000,
    "g_area": 1.0,
    "g_area_unclipped": 1.46,
    "g_min": 0.3,
    "g_max": 3.0,
    "cx_offset_raw": -2,
    "cx_offset_filtered": -1.8,
    "lyapunov_V": 1.62,
    "lyapunov_dV": -0.03,
    "lyapunov_decreasing": true
  }
}
```

### 2.7 符号化模块

```json
{
  "symbolization": {
    "sigma_t": {
      "P": "C",
      "A": "MED",
      "delta_P": "STABLE",
      "delta_A": "STABLE",
      "D": "DET"
    },
    "position_bin_raw_cx": 158,
    "position_bin_boundaries": [-160, -80, -20, 20, 80, 160],
    "area_bin_raw": 3421,
    "area_bin_boundaries": [0, 500, 1500, 4000, 8000, 20000],
    "delta_px_raw": 3,
    "delta_area_raw": 45,
    "delta_p_boundary": 10,
    "delta_a_boundary": 0.2
  }
}
```

### 2.8 STL规则引擎

```json
{
  "rules": {
    "R1": {
      "rho_raw": 45.0,
      "mu_R1": 45.0,
      "J_max": 48,
      "abs_delta_cx": 3,
      "normalized": 0.94,
      "verdict": "PASS",
      "hard_violation": false
    },
    "R3": {
      "rho_raw": 5,
      "W_max": 5,
      "frames_since_lost": 0,
      "normalized": 1.0,
      "verdict": "PASS"
    },
    "R4": {
      "rho_raw": 12.0,
      "eps_reacq": 20,
      "abs_position_error": 8,
      "predicted_position": [162, 93],
      "actual_position": [158, 90],
      "normalized": 0.6,
      "verdict": "PASS",
      "hard_violation": false
    }
  }
}
```

### 2.9 融合判定

```json
{
  "fusion": {
    "detector_confidence": 0.87,
    "rho_R1_raw": 45.0,
    "rho_R3_raw": 5,
    "rho_R4_raw": 12.0,
    "n_R3": 1.0,
    "n_R4": 0.6,
    "symbolic_margin": 0.6,
    "symbolic_margin_unit": 0.8,
    "alpha": 0.6,
    "final_confidence": 0.81,
    "verdict": "SMOOTH_FUSION",
    "hard_violation_triggered": false,
    "hard_violation_rule": null
  }
}
```

### 2.10 R2目标切换仲裁

```json
{
  "target_switch": {
    "active": false,
    "observation_window_count": 0,
    "W_obs": 3,
    "area_burst_magnitude": 0.12,
    "delta_P_at_burst": "STABLE",
    "switch_detected": false,
    "verdict": "NORMAL",
    "track_id_reset": false,
    "new_track_id": null
  }
}
```

### 2.11 FSM决策

```json
{
  "fsm": {
    "current_state": "TRACKING",
    "previous_state": "TRACKING",
    "state_duration_frames": 567,
    "transition_triggered": false,
    "transition_reason": null,
    "conf_threshold_low": 0.3,
    "conf_threshold_mid": 0.6
  }
}
```

### 2.12 五层过滤

```json
{
  "five_layer_filter": {
    "layer_1_confidence": {"passed": true, "value": 0.81},
    "layer_2_roi": {"passed": true, "in_roi": true},
    "layer_3_distance": {"passed": true, "distance_estimate": 2.3},
    "layer_4_fusion": {"passed": true, "cv_dl_agreement": 0.92},
    "layer_5_risk": {"passed": true, "risk_score": 0.05},
    "all_passed": true,
    "first_failure_layer": null
  }
}
```

### 2.13 系统性能

```json
{
  "performance": {
    "total_pipeline_ms": 10.45,
    "breakdown_ms": {
      "perception_inference": 3.45,
      "cv_supplement": 1.23,
      "uncertainty": 0.15,
      "kalman_predict": 0.05,
      "kalman_update": 0.08,
      "visual_servo": 0.02,
      "symbolization": 0.03,
      "rules_evaluation": 0.04,
      "fusion": 0.02,
      "target_switch": 0.01,
      "fsm": 0.01,
      "five_layer_filter": 0.06,
      "apf": 4.50,
      "uart_encode": 0.01,
      "json_serialization": 0.50,
      "io_write": 0.29
    },
    "fps_instantaneous": 29.8,
    "fps_window_avg_30": 30.1,
    "fps_window_min_30": 27.5,
    "fps_window_max_30": 31.2,
    "memory_usage_mb": 128.5,
    "gpu_memory_usage_mb": 345.0,
    "gpu_utilization_pct": 22.0
  }
}
```

### 2.14 实验元数据（仅首帧写入）

```json
{
  "experiment_metadata": {
    "git_commit": "abc1234",
    "config_file_hash": "md5:def5678",
    "python_version": "3.11.9",
    "pytorch_version": "2.5.1+cu128",
    "opencv_version": "4.10.0",
    "cuda_version": "12.8",
    "gpu_name": "NVIDIA GeForce RTX 5090",
    "gpu_memory_total_mb": 32768,
    "cpu_name": "Intel Xeon Platinum 8350C",
    "cpu_cores": 16,
    "ram_total_mb": 65536,
    "os": "Windows 11",
    "full_config_snapshot": {},
    "dataset_path": "/data/kitti_tracking",
    "dataset_split_name": "calibration",
    "dataset_split_frame_count": 1500,
    "timestamp_start": "2026-07-21T15:00:00.000000"
  }
}
```

---

## 3. 模块实现要求

### 3.1 基类强制继承

所有数据采集模块**必须**继承自 `common/data_collector.py` 中的 `BaseDataCollector`:

```python
class BaseDataCollector:
    def collect(self) -> dict:
        """Return all metrics for this module as a flat dict with namespace prefix."""
        raise NotImplementedError
```

### 3.2 必装工具

每个模块目录下**必须**存在 `metrics.py`，包含该模块的 `collect()` 实现:

```text
perception/metrics.py
cv_supplement/metrics.py
tracking/metrics.py
control/metrics.py
symbolic/metrics.py
decision/metrics.py
```

### 3.3 主日志管理器

`common/logger.py` 统一管理终端输出与文件写入，每帧调用一次 `logger.record(frame_data)`。

---

## 4. 实验后分析脚本

项目必须提供以下分析脚本（放在 `experiments/` 下）:

| 脚本 | 功能 |
| --- | --- |
| `plot_timeseries.py` | 任意字段的时间序列折线图（多字段叠加对比） |
| `plot_distribution.py` | 任意字段的分布直方图/箱线图 |
| `plot_correlation.py` | 字段间相关性热力图 |
| `compute_statistics.py` | 全部数值字段的均值/中位数/标准差/p5/p95 |
| `detect_anomalies.py` | 异常帧自动检测（NIS越界、KF发散、硬性否决等） |
| `compare_experiments.py` | 两次实验的逐字段对比 |

---

## 5. 数据存储与命名

```text
logs/
├── 2026-07-21_150000_calibration_run01/
│   ├── frame_log.csv             # 主存储: 每帧一行CSV，含所有平铺列
│   ├── frame_log.jsonl           # 辅助存储: 每帧一条JSON，含嵌套结构
│   ├── experiment_meta.json      # 实验元数据（单文件）
│   ├── summary_statistics.json   # 实验后自动生成的统计摘要
│   └── anomalies.json            # 异常帧索引与原因
├── 2026-07-21_160000_ablation_alpha03/
│   └── ...
```

目录命名格式: `YYYY-MM-DD_HHmmss_<实验描述>`

---

## 6. 合规检查

代码审查时，以下检查项**必须全部通过**:

- [ ] 每个模块目录下存在 `metrics.py` 且实现了 `collect()` 方法
- [ ] 运行 `python -c "from common.logger import DataLogger"` 无 ImportError
- [ ] 运行任意测试脚本后 `logs/` 下生成 `frame_log.jsonl`
- [ ] `frame_log.jsonl` 中每条记录包含本文档第2节列出的**所有**顶层字段
- [ ] 第一条记录包含 `experiment_metadata`
- [ ] 终端输出每帧只占一行且不超过80字符
- [ ] 无模块静默丢弃数据（所有 `collect()` 返回值被 `logger.record()` 实际写入）

---

*本文档为强制性技术规范，无豁免条款。未实现数据采集的模块不得通过代码审查。*
