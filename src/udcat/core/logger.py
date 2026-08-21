"""Structured per-frame logger for reproducible UDCAT experiments."""
import json
import os
import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    # Custom JSON encoder that handles numpy types.

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


class DataLogger:
    # Centralized data logger: terminal output + CSV + JSONL file logging. Usage: logger = DataLogger("experiment_name"); for frame_data in pipeline_output: logger.record(frame_data); logger.close()

    TERMINAL_FORMAT = (
        "[Frame {frame:07d}] FPS:{fps:5.1f} | conf:{conf:.2f} u:{u:.2f} "
        "area:{area:5d} | {kf_status} FSM:{fsm:6s} | final:{final:.2f} "
        "R1:{r1:4s} R3:{r3:.1f} R4:{r4:.1f}"
    )

    def __init__(self, experiment_name: str = None, log_dir: str = None):
        self._project_root = Path(__file__).resolve().parents[3]
        if log_dir is None:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            name = experiment_name or "run"
            log_dir = self._project_root / "logs" / f"{timestamp}_{name}"
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)

        self._csv_path = self._log_dir / "frame_log.csv"
        self._jsonl_path = self._log_dir / "frame_log.jsonl"
        self._meta_path = self._log_dir / "experiment_meta.json"
        self._anomalies_path = self._log_dir / "anomalies.json"
        self._summary_path = self._log_dir / "summary_statistics.json"
        self._schema_path = self._log_dir / "data_schema.json"

        self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._jsonl_file = open(self._jsonl_path, "w", encoding="utf-8")
        self._csv_header_written = False
        self._csv_fields: List[str] = []
        self._anomalies: List[Dict] = []
        self._frame_count = 0
        self._start_time = time.time()

    def record(self, frame_data: Dict[str, Any]) -> None:
        # Record one frame of data to terminal, CSV, and JSONL.
        frame_data = self._sanitize(frame_data)
        self._frame_count += 1

        # Terminal output
        self._print_frame(frame_data)

        # JSONL output
        self._jsonl_file.write(json.dumps(frame_data, cls=NumpyEncoder, ensure_ascii=False) + "\n")

        # CSV output (flattened)
        flat = self._flatten(frame_data)
        if not self._csv_header_written:
            self._csv_fields = list(flat.keys())
            self._csv_writer.writerow(self._csv_fields)
            self._csv_header_written = True
        self._csv_writer.writerow([flat.get(key) for key in self._csv_fields])
        self._csv_file.flush()
        self._jsonl_file.flush()

        # Anomaly detection
        self._detect_anomaly(frame_data)

    def write_meta(self, meta: Dict[str, Any]) -> None:
        # Write experiment metadata (first frame only).
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, cls=NumpyEncoder, ensure_ascii=False, indent=2)

    def close(self) -> None:
        # Close all file handles and write anomalies.
        elapsed = time.time() - self._start_time
        self._csv_file.close()
        self._jsonl_file.close()

        # Write anomalies
        summary = {
            "total_frames": self._frame_count,
            "elapsed_seconds": elapsed,
            "average_fps": self._frame_count / max(elapsed, 0.001),
            "anomalies": self._anomalies,
        }
        with open(self._anomalies_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, cls=NumpyEncoder, ensure_ascii=False, indent=2)
        with open(self._summary_path, "w", encoding="utf-8") as f:
            json.dump({"total_frames": self._frame_count,
                       "elapsed_seconds": elapsed,
                       "average_fps": self._frame_count / max(elapsed, 0.001)},
                      f, cls=NumpyEncoder, ensure_ascii=False, indent=2)
        with open(self._schema_path, "w", encoding="utf-8") as f:
            json.dump({"schema_version": "udcat-frame-v1", "fields": self._csv_fields,
                       "null_policy": "null means unavailable; no silent imputation"},
                      f, ensure_ascii=False, indent=2)

    def get_log_dir(self) -> Path:
        return self._log_dir

    def _print_frame(self, data: Dict[str, Any]) -> None:
        # Print one-line terminal summary per frame.
        try:
            perf = data.get("performance", {})
            fusion = data.get("fusion", {})
            rules = data.get("rules", {})
            kf = data.get("kalman", {})
            fsm = data.get("fsm", {})

            fps = perf.get("fps_instantaneous", 0)
            conf = data.get("perception", {}).get("detector_confidence", 0)
            u = data.get("uncertainty", {}).get("u_t", 0)
            area = data.get("cv_supplement", {}).get("estimated_area_px", 0)
            kf_ok = "KF_ok" if kf.get("numerical_stability_ok", True) else "KF_div"
            fsm_state = fsm.get("current_state", "INIT")
            final = fusion.get("final_confidence", 0)
            r1_status = "HARD" if rules.get("R1", {}).get("hard_violation", False) else "ok"
            r3_val = rules.get("R3", {}).get("normalized", 0)
            r4_val = rules.get("R4", {}).get("normalized", 0)

            line = self.TERMINAL_FORMAT.format(
                frame=data.get("frame_index", self._frame_count),
                fps=fps,
                conf=conf,
                u=u,
                area=area,
                kf_status=kf_ok,
                fsm=fsm_state[:6],
                final=final,
                r1=r1_status,
                r3=r3_val,
                r4=r4_val,
            )
            print(line, flush=True)
        except Exception:
            # Fallback: raw frame index
            print(f"[Frame {self._frame_count:07d}]", flush=True)

    def _sanitize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # Ensure all values are JSON-serializable.
        result = {}
        for key, value in data.items():
            if isinstance(value, dict):
                result[key] = self._sanitize(value)
            elif isinstance(value, np.ndarray):
                result[key] = value.tolist()
            elif isinstance(value, (np.integer,)):
                result[key] = int(value)
            elif isinstance(value, (np.floating,)):
                result[key] = float(value)
            elif isinstance(value, np.bool_):
                result[key] = bool(value)
            else:
                result[key] = value
        return result

    def _flatten(self, data: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        # Flatten nested dict for CSV output.
        result = {}
        for key, value in data.items():
            full_key = f"{prefix}{key}" if prefix else key
            if isinstance(value, dict):
                result.update(self._flatten(value, f"{full_key}_"))
            elif isinstance(value, (list, np.ndarray)):
                result[full_key] = json.dumps(value, cls=NumpyEncoder)
            else:
                result[full_key] = value
        return result

    def _detect_anomaly(self, data: Dict[str, Any]) -> None:
        # Detect anomalies in frame data.
        kf = data.get("kalman", {})
        fusion = data.get("fusion", {})
        rules = data.get("rules", {})

        anomalies_this_frame = []

        if kf.get("near_singular_warning", False):
            anomalies_this_frame.append("KF_NEAR_SINGULAR")
        if not kf.get("numerical_stability_ok", True):
            anomalies_this_frame.append("KF_UNSTABLE")
        if kf.get("nis_scalar", 0) > 10:
            anomalies_this_frame.append("NIS_OUT_OF_BOUNDS")
        if fusion.get("hard_violation_triggered", False):
            anomalies_this_frame.append(f"HARD_VIOLATION_{fusion.get('hard_violation_rule', 'UNKNOWN')}")
        if rules.get("R1", {}).get("hard_violation", False):
            anomalies_this_frame.append("R1_TELEPORT")
        if rules.get("R4", {}).get("hard_violation", False):
            anomalies_this_frame.append("R4_SEVERE_REACQ")

        for anomaly in anomalies_this_frame:
            self._anomalies.append({
                "frame": data.get("frame_index", self._frame_count),
                "type": anomaly,
                "timestamp": data.get("timestamp_unix", time.time()),
            })
