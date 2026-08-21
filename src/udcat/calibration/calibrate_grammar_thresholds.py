"""
模块名: calibration.calibrate_grammar_thresholds
功能: Full KITTI-driven calibration pipeline for EdgeSentinel symbolic thresholds
所属系统: EdgeSentinel
创建日期: 2026-07-21
最后修改: 2026-08-18
DEPRECATED (2026-08-18): KITTI retired by user decision; symbolic thresholds
stay at engineering defaults pending red-ball motion GT calibration.
"""
import os
from typing import Any

import numpy as np
import yaml

from udcat.calibration.stats_collector import StatsCollector
from udcat.calibration.distribution_plotter import DistributionPlotter


class CalibrationRunner:
    """Orchestrates KITTI frame parsing, nearest-neighbour object matching,
    occlusion simulation, statistics collection, plotting, and YAML export.

    Streaming mode — processes one frame file at a time, keeping minimal
    state between iterations.  The four calibrated parameters are:

    * J_max              — p99.5 of |Δcx|  (inter-frame centre-x jump)
    * area_change_rate_max — p99.5 of |A_t / A_{t-1} - 1|
    * eps_reacq          — p95  of reacquisition L2 prediction error
    * W_max              — occlusion-window candidate from lost durations
    """

    # Maximum L2 distance (pixels) between bbox centres for same-class matching.
    MATCH_DIST_THRESH: float = 80.0
    # Multiplier applied to MATCH_DIST_THRESH for reacquisition candidates.
    REACQ_DIST_FACTOR: float = 1.8
    # Maximum number of frames a lost object is tracked before permanent removal.
    MAX_LOST_AGE: int = 90
    # Minimum bbox area (pixels²) to avoid degenerate ratio computations.
    MIN_AREA: float = 1.0
    # Number of KITTI frames expected in the sequence.
    NUM_FRAMES: int = 7481

    def __init__(self, kitti_dir: str, output_dir: str) -> None:
        """Args:
            kitti_dir:  Path to directory containing 000000.txt … 007480.txt.
            output_dir: Directory where plots, stats JSON, and YAML are written.
        """
        self.kitti_dir = kitti_dir
        self.output_dir = output_dir
        self.stats = StatsCollector()
        self.plotter = DistributionPlotter(self.stats, output_dir)
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    #  Main calibration loop
    # ------------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        """Execute the full calibration pipeline.

        Returns a dict with keys ``summary``, ``stats_json``, ``plots``, ``yaml``.
        """
        prev_objects: list[dict[str, Any]] = []
        # lost_registry tracks objects that disappeared but may reappear.
        lost_registry: dict[int, dict[str, Any]] = {}
        # active_tracks holds currently-visible objects with velocity.
        active_tracks: dict[int, dict[str, Any]] = {}
        next_obj_id: int = 0

        for frame_idx in range(self.NUM_FRAMES):
            filename = f"{frame_idx:06d}.txt"
            filepath = os.path.join(self.kitti_dir, filename)
            curr_objects = self._parse_kitti_file(filepath)

            # ---- empty-frame handling ----------------------------------
            if not curr_objects:
                # Age existing lost entries first, then flush actives in
                self._age_lost_entries(lost_registry)
                self._flush_active_to_lost(active_tracks, lost_registry)
                prev_objects = []
                continue

            # ---- inter-frame deltas & area-change rates ----------------
            if prev_objects:
                matches = self._match_objects(prev_objects, curr_objects)
                for prev_obj, curr_obj in matches:
                    delta_cx = self._extract_cx(curr_obj) - self._extract_cx(prev_obj)
                    self.stats.add_inter_frame_delta(delta_cx)

                    prev_a = self._extract_area(prev_obj)
                    curr_a = self._extract_area(curr_obj)
                    if prev_a > self.MIN_AREA:
                        area_rate = abs(curr_a / prev_a - 1.0)
                        self.stats.add_area_change_rate(area_rate)

            # ---- occlusion simulation ----------------------------------
            matched_curr: set[int] = set()
            reacquired_ids: set[int] = set()

            # Phase A: attempt reacquisition of lost objects (wider gate)
            for oid, lost in list(lost_registry.items()):
                best_idx = self._find_closest(
                    lost, curr_objects, matched_curr,
                    self.MATCH_DIST_THRESH * self.REACQ_DIST_FACTOR,
                )
                if best_idx < 0:
                    continue

                obj = curr_objects[best_idx]
                # Predict position via constant-velocity extrapolation
                vx = lost.get("vx", 0.0)
                vy = lost.get("vy", 0.0)
                pred_cx = lost["last_cx"] + vx * lost["frames_lost"]
                pred_cy = lost["last_cy"] + vy * lost["frames_lost"]
                err = np.sqrt(
                    (self._extract_cx(obj) - pred_cx) ** 2
                    + (self._extract_cy(obj) - pred_cy) ** 2
                )
                self.stats.add_reacq_error(err)
                self.stats.add_lost_duration(lost["frames_lost"])

                matched_curr.add(best_idx)
                reacquired_ids.add(oid)
                # Re-activate the track, retaining its velocity estimate
                active_tracks[oid] = self._make_track(obj, vx, vy)

            for oid in reacquired_ids:
                lost_registry.pop(oid, None)

            # Phase B: match remaining detections to active tracks
            matched_active: set[int] = set()
            for oid, track in list(active_tracks.items()):
                best_idx = self._find_closest(
                    track, curr_objects, matched_curr,
                    self.MATCH_DIST_THRESH,
                )
                if best_idx < 0:
                    continue
                obj = curr_objects[best_idx]
                # Update velocity from inter-frame displacement
                new_vx = self._extract_cx(obj) - track["cx"]
                new_vy = self._extract_cy(obj) - track["cy"]
                track["last_cx"] = track["cx"]
                track["last_cy"] = track["cy"]
                track["cx"] = self._extract_cx(obj)
                track["cy"] = self._extract_cy(obj)
                track["area"] = self._extract_area(obj)
                track["vx"] = new_vx
                track["vy"] = new_vy
                matched_curr.add(best_idx)
                matched_active.add(oid)

            # Phase C: unmatched active tracks → lost registry
            for oid in list(active_tracks.keys()):
                if oid in matched_active or oid in reacquired_ids:
                    continue
                track = active_tracks.pop(oid)
                track["frames_lost"] = 1
                lost_registry[oid] = track

            # Phase D: unmatched detections → new tracks
            for i, obj in enumerate(curr_objects):
                if i in matched_curr:
                    continue
                oid = next_obj_id
                next_obj_id += 1
                active_tracks[oid] = self._make_track(obj)

            # Phase E: age lost-registry entries, remove expired
            expired: list[int] = []
            for oid, lost in lost_registry.items():
                lost["frames_lost"] += 1
                if lost["frames_lost"] > self.MAX_LOST_AGE:
                    expired.append(oid)
            for oid in expired:
                lost_registry.pop(oid, None)

            prev_objects = curr_objects

        # ---- produce outputs -------------------------------------------
        summary = self.stats.get_summary()
        stats_path = os.path.join(self.output_dir, "calibration_stats.json")
        self.stats.save(stats_path)

        plot_paths = self.plotter.plot_all()

        yaml_path = self._write_calibrated_yaml(summary)

        return {
            "summary": summary,
            "stats_json": stats_path,
            "plots": plot_paths,
            "yaml": yaml_path,
        }

    # ------------------------------------------------------------------
    #  KITTI parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_kitti_file(filepath: str) -> list[dict[str, Any]]:
        """Parse one KITTI label file into a list of per-object dicts.

        Each line: type trunc occlusion alpha bbox_l t r b dim_h w l loc_x y z rot_y.
        Returns an empty list when the file is missing or contains no valid lines.
        """
        if not os.path.exists(filepath):
            return []
        objects: list[dict[str, Any]] = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 15:
                    continue
                objects.append({
                    "type":       parts[0],
                    "truncation": float(parts[1]),
                    "occlusion":  int(parts[2]),
                    "alpha":      float(parts[3]),
                    "bbox_l":     float(parts[4]),
                    "bbox_t":     float(parts[5]),
                    "bbox_r":     float(parts[6]),
                    "bbox_b":     float(parts[7]),
                    "dim_h":      float(parts[8]),
                    "dim_w":      float(parts[9]),
                    "dim_l":      float(parts[10]),
                    "loc_x":      float(parts[11]),
                    "loc_y":      float(parts[12]),
                    "loc_z":      float(parts[13]),
                    "rotation_y": float(parts[14]),
                })
        return objects

    # ------------------------------------------------------------------
    #  Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_cx(obj: dict[str, Any]) -> float:
        """Horizontal centre of the 2D bounding box (pixels)."""
        return (obj["bbox_l"] + obj["bbox_r"]) / 2.0

    @staticmethod
    def _extract_cy(obj: dict[str, Any]) -> float:
        """Vertical centre of the 2D bounding box (pixels)."""
        return (obj["bbox_t"] + obj["bbox_b"]) / 2.0

    @staticmethod
    def _extract_area(obj: dict[str, Any]) -> float:
        """2D bounding-box area in pixels², clamped to 0.01 minimum."""
        w = obj["bbox_r"] - obj["bbox_l"]
        h = obj["bbox_b"] - obj["bbox_t"]
        return max(w * h, 0.01)

    # ------------------------------------------------------------------
    #  Nearest-neighbour matching (greedy, same-class)
    # ------------------------------------------------------------------
    def _match_objects(
        self,
        prev_objects: list[dict[str, Any]],
        curr_objects: list[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Greedy nearest-neighbour matching between two consecutive frames.

        Only objects of the same class within MATCH_DIST_THRESH pixels are
        candidates.  Each object is matched at most once.

        Returns:
            List of ``(prev_obj, curr_obj)`` matched pairs.
        """
        if not prev_objects or not curr_objects:
            return []

        # Collect all candidate pairs and sort by distance (ascending)
        candidates: list[tuple[float, int, int]] = []
        for i, prev in enumerate(prev_objects):
            px, py = self._extract_cx(prev), self._extract_cy(prev)
            for j, curr in enumerate(curr_objects):
                if prev["type"] != curr["type"]:
                    continue
                dx = px - self._extract_cx(curr)
                dy = py - self._extract_cy(curr)
                dist = np.sqrt(dx * dx + dy * dy)
                if dist < self.MATCH_DIST_THRESH:
                    candidates.append((dist, i, j))

        candidates.sort(key=lambda t: t[0])

        matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
        used_prev: set[int] = set()
        used_curr: set[int] = set()
        for _, i, j in candidates:
            if i in used_prev or j in used_curr:
                continue
            matches.append((prev_objects[i], curr_objects[j]))
            used_prev.add(i)
            used_curr.add(j)
        return matches

    # ------------------------------------------------------------------
    #  Track helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_track(
        obj: dict[str, Any], vx: float = 0.0, vy: float = 0.0
    ) -> dict[str, Any]:
        """Create a track-state dict from a detection."""
        return {
            "class":   obj["type"],
            "cx":      (obj["bbox_l"] + obj["bbox_r"]) / 2.0,
            "cy":      (obj["bbox_t"] + obj["bbox_b"]) / 2.0,
            "area":    max((obj["bbox_r"] - obj["bbox_l"]) * (obj["bbox_b"] - obj["bbox_t"]), 0.01),
            "last_cx": (obj["bbox_l"] + obj["bbox_r"]) / 2.0,
            "last_cy": (obj["bbox_t"] + obj["bbox_b"]) / 2.0,
            "vx":      vx,
            "vy":      vy,
            "frames_lost": 0,
        }

    def _find_closest(
        self,
        track: dict[str, Any],
        objects: list[dict[str, Any]],
        skip_indices: set[int],
        max_dist: float,
    ) -> int:
        """Return index of the closest same-class object within *max_dist*,
        or -1 if none qualifies.  Objects in *skip_indices* are excluded."""
        best_dist = float("inf")
        best_idx = -1
        for i, obj in enumerate(objects):
            if i in skip_indices:
                continue
            if obj["type"] != track["class"]:
                continue
            dx = track["cx"] - self._extract_cx(obj)
            dy = track["cy"] - self._extract_cy(obj)
            dist = np.sqrt(dx * dx + dy * dy)
            if dist < best_dist and dist < max_dist:
                best_dist = dist
                best_idx = i
        return best_idx

    def _age_lost_entries(
        self, lost_registry: dict[int, dict[str, Any]]
    ) -> None:
        """Increment frames_lost on every entry in the lost registry;
        remove those that exceed MAX_LOST_AGE."""
        expired: list[int] = []
        for oid, lost in lost_registry.items():
            lost["frames_lost"] += 1
            if lost["frames_lost"] > self.MAX_LOST_AGE:
                expired.append(oid)
        for oid in expired:
            lost_registry.pop(oid, None)

    def _flush_active_to_lost(
        self,
        active_tracks: dict[int, dict[str, Any]],
        lost_registry: dict[int, dict[str, Any]],
    ) -> None:
        """Move all active tracks into the lost registry with frames_lost=1
        (used on empty frames, AFTER existing lost entries have been aged)."""
        for oid, track in list(active_tracks.items()):
            track["frames_lost"] = 1
            lost_registry[oid] = track
        active_tracks.clear()

    # ------------------------------------------------------------------
    #  YAML export
    # ------------------------------------------------------------------
    def _write_calibrated_yaml(self, summary: dict[str, Any]) -> str:
        """Write the calibrated symbolic thresholds to a YAML file."""
        calibrated: dict[str, Any] = {
            "symbolic": {
                "J_max":                round(summary["J_max"], 2),
                "W_max":                summary["W_max_candidate"],
                "eps_reacq":            round(summary["eps_reacq"], 2),
                "area_change_rate_max": round(summary["area_change_rate_max"], 4),
            },
            "calibration_meta": {
                "num_delta_cx_samples":   summary["num_delta_cx_samples"],
                "num_area_change_samples": summary["num_area_change_samples"],
                "num_reacq_errors":       summary["num_reacq_errors"],
                "num_lost_durations":     summary["num_lost_durations"],
            },
        }
        yaml_path = os.path.join(self.output_dir, "calibrated_thresholds.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(calibrated, f, default_flow_style=False, sort_keys=False)
        return yaml_path
