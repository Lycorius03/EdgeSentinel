#!/usr/bin/env python3
"""
模块名: tools.cross_platform_test
功能: Cross-platform validation script — detects the current platform,
      reports available capabilities, and runs basic smoke tests.
所属系统: EdgeSentinel
创建日期: 2026-07-21
最后修改: 2026-07-21

Usage
-----
    python tools/cross_platform_test.py          # full auto-detect
    python tools/cross_platform_test.py --quick  # platform probe only

Behaviour by platform
---------------------
+--------------+--------------------------------------------+
| Platform     | Test behaviour                             |
+==============+============================================+
| WINDOWS      | Full suite: CUDA probe, OpenCV imread,     |
|              | JSON round-trip, timestamp monotonicity,   |
|              | path joining, RAM estimate, import checks  |
|              | for all EdgeSentinel modules.              |
+--------------+--------------------------------------------+
| LINUX        | Headless mode: skips display-dependent     |
|              | tests (e.g. cv2.imshow).  CUDA probe if    |
|              | torch is installed.  JSON + path + RAM.    |
+--------------+--------------------------------------------+
| OPENMV       | Minimal smoke: RAM, JSON, timestamp, path. |
|              | Skips all heavy imports and numpy tests.   |
|              | Runs within the 1 MB SRAM budget.          |
+--------------+--------------------------------------------+
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import List, Tuple

# Ensure the project root is on sys.path.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ---------------------------------------------------------------------------
# OpenMV stub guard — if we cannot import the compat module at all it is
# likely an OpenMV environment without the file on its filesystem.
# ---------------------------------------------------------------------------
try:
    from udcat.core.platform_compat import (
        PlatformCompat,
        get_platform,
        is_windows,
        is_openmv,
        is_linux,
        get_platform_name,
        available_ram_kb,
        supports_cuda,
        supports_opencv,
        opencv_imread_safe,
        json_dumps_safe,
        timestamp_now,
        path_join_safe,
        WINDOWS,
        OPENMV,
        LINUX,
    )
except ImportError as exc:
    print(f"[FATAL] Cannot import platform_compat: {exc}", flush=True)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Test result recording
# ---------------------------------------------------------------------------

class TestResults:
    """Accumulator for test pass/fail counts."""

    def __init__(self) -> None:
        self.total: int = 0
        self.passed: int = 0
        self.failed: int = 0
        self.skipped: int = 0
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def run(self, label: str, test_fn, skip: bool = False) -> None:
        """Execute *test_fn*; if *skip* is True, record as skipped."""
        self.total += 1
        if skip:
            self.skipped += 1
            print(f"  SKIP  {label}")
            return
        try:
            test_fn()
            self.passed += 1
            print(f"  PASS  {label}")
        except AssertionError as exc:
            self.failed += 1
            msg = f"{label} -- {exc}"
            self.errors.append(msg)
            print(f"  FAIL  {msg}")
        except Exception as exc:
            self.failed += 1
            msg = f"{label} -- {exc}"
            self.errors.append(msg)
            print(f"  FAIL  {msg}")
            # Uncomment next line to see full traceback on failures:
            # traceback.print_exc()

    def summarize(self) -> None:
        """Print a one-line summary banner."""
        print()
        print("=" * 62)
        status = "ALL PASSED" if self.failed == 0 else "FAILURES"
        print(f"RESULTS: {self.total} tests | "
              f"{self.passed} passed | "
              f"{self.failed} failed | "
              f"{self.skipped} skipped | "
              f"--> {status}")
        if self.errors:
            print("ERRORS:")
            for e in self.errors:
                print(f"  - {e}")
        if self.warnings:
            print("WARNINGS:")
            for w in self.warnings:
                print(f"  - {w}")
        print("=" * 62)

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def run_tests(quick: bool = False) -> int:
    """Execute all platform-relevant tests.  Returns 0 on success, 1 on failure."""

    pc = get_platform()
    platform_name = pc.get_platform_name()
    is_openmv_platform = pc.is_openmv()
    is_windows_platform = pc.is_windows()
    is_linux_platform = pc.is_linux()

    r = TestResults()

    # -- banner -------------------------------------------------------------
    print("EdgeSentinel Cross-Platform Test")
    print("-" * 62)
    print(f"  Platform        : {platform_name}")
    print(f"  Python           : {sys.version}")
    print(f"  Available RAM KB : {available_ram_kb():,}")
    print(f"  CUDA available   : {supports_cuda()}")
    print(f"  OpenCV available : {supports_opencv()}")
    print("-" * 62)

    if quick:
        print("Quick mode: platform probe only, no functional tests.")
        r.summarize()
        return 0 if r.all_passed else 1

    # ======================================================================
    # Group 1 — Platform detection correctness
    # ======================================================================
    print("\n[1] Platform Detection")

    def _test_platform_name_valid():
        assert platform_name in (WINDOWS, OPENMV, LINUX), \
            f"Unrecognized platform: {platform_name}"

    def _test_booleans_exclusive():
        flags = (pc.is_windows(), pc.is_openmv(), pc.is_linux())
        assert sum(flags) == 1, \
            f"Exactly one platform flag must be True, got: {flags}"

    r.run("platform name is valid", _test_platform_name_valid)
    r.run("boolean flags are mutually exclusive", _test_booleans_exclusive)

    # ======================================================================
    # Group 2 — RAM probe
    # ======================================================================
    print("\n[2] RAM Probe")

    def _test_ram_positive():
        ram = pc.available_ram_kb()
        assert ram > 0, f"RAM must be positive, got {ram}"

    def _test_ram_reasonable():
        ram = pc.available_ram_kb()
        if is_openmv_platform:
            assert ram < 2048, f"OpenMV expected < 2 MB SRAM, got {ram} KB"
        else:
            assert ram > 100_000, f"CPython expected > 100 MB, got {ram} KB"

    r.run("available_ram_kb > 0", _test_ram_positive)
    r.run("RAM within expected range", _test_ram_reasonable)

    # ======================================================================
    # Group 3 — JSON serialization
    # ======================================================================
    print("\n[3] JSON Serialization")

    def _test_json_basic():
        data = {"a": 1, "b": "hello", "c": [1, 2, 3], "d": {"nested": True}}
        result = pc.json_dumps_safe(data)
        assert isinstance(result, str), f"Expected str, got {type(result)}"
        assert '"a": 1' in result
        assert '"b": "hello"' in result

    def _test_json_numpy():
        # Only run on CPython (numpy available).
        try:
            import numpy as np
        except ImportError:
            raise AssertionError(
                "numpy not available — JSON numpy test requires numpy"
            )
        data = {"int64": np.int64(42), "float32": np.float32(3.14),
                "array": np.array([1, 2, 3]), "bool_": np.bool_(True)}
        result = pc.json_dumps_safe(data)
        assert "42" in result
        assert "3.14" in result
        assert "[1, 2, 3]" in result
        assert "true" in result

    def _test_json_empty():
        assert pc.json_dumps_safe({}) in ("{}", "{}")
        assert pc.json_dumps_safe([]) in ("[]", "[]")

    numpy_skip = is_openmv_platform
    r.run("basic JSON round-trip", _test_json_basic)
    r.run("numpy types in JSON", _test_json_numpy, skip=numpy_skip)
    r.run("empty structures", _test_json_empty)

    # ======================================================================
    # Group 4 — Timestamp
    # ======================================================================
    print("\n[4] Timestamp")

    def _test_timestamp_monotonic():
        t1 = pc.timestamp_now()
        # burn a tiny amount of CPU
        _ = sum(range(1000))
        t2 = pc.timestamp_now()
        assert t2 >= t1, f"Timestamp not monotonic: {t1=}, {t2=}"

    def _test_timestamp_positive():
        t = pc.timestamp_now()
        assert t > 0, f"Timestamp should be positive, got {t}"

    r.run("timestamp is monotonic", _test_timestamp_monotonic)
    r.run("timestamp is positive", _test_timestamp_positive)

    # ======================================================================
    # Group 5 — Path joining
    # ======================================================================
    print("\n[5] Path Joining")

    def _test_path_join_two():
        result = pc.path_join_safe("base", "sub")
        # Both '/' and '\\' are acceptable depending on platform.
        assert "base" in result
        assert "sub" in result
        assert len(result) > len("base") + len("sub") - 1

    def _test_path_join_multiple():
        result = pc.path_join_safe("a", "b", "c", "d.txt")
        assert "a" in result and "d.txt" in result

    def _test_path_join_empty():
        assert pc.path_join_safe() == ""

    def _test_path_join_single():
        assert pc.path_join_safe("only") == "only"

    def _test_path_join_trailing_slash():
        result = pc.path_join_safe("dir/", "file.txt")
        assert "dir" in result
        assert "file.txt" in result

    r.run("path join two components", _test_path_join_two)
    r.run("path join multiple components", _test_path_join_multiple)
    r.run("path join with no args", _test_path_join_empty)
    r.run("path join single component", _test_path_join_single)
    r.run("path join trailing slash", _test_path_join_trailing_slash)

    # ======================================================================
    # Group 6 — Image reading (CPython only)
    # ======================================================================
    print("\n[6] Image Reading")

    def _test_imread_missing():
        try:
            pc.opencv_imread_safe("/nonexistent/path/img.jpg")
            raise AssertionError("Expected FileNotFoundError for missing file")
        except FileNotFoundError:
            pass  # expected
        except RuntimeError:
            pass  # OpenMV fallback (though this test runs on CPython)

    def _test_imread_with_opencv():
        if not pc.supports_opencv():
            raise AssertionError(
                "OpenCV not available — cannot test imread"
            )
        import cv2
        import numpy as np
        # Create a tiny test image and write it.
        test_img = np.zeros((32, 32, 3), dtype=np.uint8)
        tmp_path = os.path.join(_PROJECT_ROOT, "logs", "_test_imread.png")
        os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
        cv2.imwrite(tmp_path, test_img)
        try:
            result = pc.opencv_imread_safe(tmp_path)
            assert isinstance(result, np.ndarray), \
                f"Expected ndarray, got {type(result)}"
            assert result.shape == (32, 32, 3), \
                f"Expected (32,32,3), got {result.shape}"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    r.run("imread missing file raises", _test_imread_missing, skip=is_openmv_platform)
    r.run("imread returns ndarray", _test_imread_with_opencv, skip=is_openmv_platform)

    # ======================================================================
    # Group 7 — EdgeSentinel module imports (Windows/Linux)
    # ======================================================================
    print("\n[7] Module Imports")

    _MODULES_TO_CHECK: List[Tuple[str, str]] = [
        ("udcat.core.config",         "udcat/core/config.py"),
        ("udcat.core.constants",      "udcat/core/constants.py"),
        ("udcat.core.exceptions",     "udcat/core/exceptions.py"),
        ("udcat.core.uncertainty",    "udcat/core/uncertainty.py"),
        ("udcat.core.scene",          "udcat/core/scene.py"),
        ("udcat.core.state",          "udcat/core/state.py"),
        ("udcat.core.builder",        "udcat/core/builder.py"),
        ("udcat.decision.five_layer_filter", "udcat/decision/five_layer_filter.py"),
        ("udcat.decision.fsm",        "udcat/decision/fsm.py"),
        ("udcat.decision.apf",        "udcat/decision/apf.py"),
        ("udcat.decision.filter_confidence", "udcat/decision/filter_confidence.py"),
        ("udcat.decision.filter_roi", "udcat/decision/filter_roi.py"),
        ("udcat.decision.filter_distance", "udcat/decision/filter_distance.py"),
        ("udcat.decision.filter_fusion", "udcat/decision/filter_fusion.py"),
        ("udcat.decision.filter_risk", "udcat/decision/filter_risk.py"),
        ("udcat.symbolic.discretize", "udcat/symbolic/discretize.py"),
        ("udcat.symbolic.discretize_position", "udcat/symbolic/discretize_position.py"),
        ("symbolic.discretize_area",  "symbolic/discretize_area.py"),
        ("symbolic.discretize_motion","symbolic/discretize_motion.py"),
        ("symbolic.rules",            "symbolic/rules.py"),
        ("symbolic.rules_robustness", "symbolic/rules_robustness.py"),
        ("symbolic.fusion",           "symbolic/fusion.py"),
        ("symbolic.target_switch",    "symbolic/target_switch.py"),
        ("tracking.state_model",      "tracking/state_model.py"),
        ("tracking.kalman_core",      "tracking/kalman_core.py"),
        ("tracking.adaptive_kalman",  "tracking/adaptive_kalman.py"),
        ("tracking.noise_adapter",    "tracking/noise_adapter.py"),
        ("control.gain_scheduler",    "control/gain_scheduler.py"),
        ("control.lyapunov",          "control/lyapunov.py"),
        ("control.adaptive_gain",     "control/adaptive_gain.py"),
        ("uart.protocol",             "uart/protocol.py"),
        ("uart.frame_encoder",        "uart/frame_encoder.py"),
        ("cv_supplement.color_segmenter","cv_supplement/color_segmenter.py"),
        ("cv_supplement.morphology",  "cv_supplement/morphology.py"),
        ("cv_supplement.contour_extractor","cv_supplement/contour_extractor.py"),
        ("cv_supplement.area_estimator","cv_supplement/area_estimator.py"),
        ("udcat.calibration.stats_collector","src/udcat/calibration/stats_collector.py"),
        ("udcat.calibration.distribution_plotter","src/udcat/calibration/distribution_plotter.py"),
        ("udcat.calibration.calibrate_grammar_thresholds","src/udcat/calibration/calibrate_grammar_thresholds.py"),
        ("udcat.calibration.nis_consistency",   "src/udcat/calibration/nis_consistency.py"),
        ("candidate_filter.color_score",   "candidate_filter/color_score.py"),
        ("candidate_filter.shape_score",   "candidate_filter/shape_score.py"),
        ("candidate_filter.cv_fallback",   "candidate_filter/cv_fallback.py"),
        ("tools.sd_parser",             "tools/sd_parser.py"),
        ("tools.deploy_firmware",       "tools/deploy_firmware.py"),
    ]

    for mod_name, src_path in _MODULES_TO_CHECK:
        full_path = os.path.join(_PROJECT_ROOT, src_path)
        skip = is_openmv_platform  # OpenMV has a different filesystem layout

        def _make_import_test(mn: str, sp: str):
            def _test():
                if not os.path.exists(os.path.join(_PROJECT_ROOT, sp)):
                    raise AssertionError(f"Source file missing: {sp}")
                __import__(mn)
            return _test

        r.run(f"import {mod_name}", _make_import_test(mod_name, src_path),
              skip=skip)

    # ======================================================================
    # Group 8 — Singleton / convenience function consistency
    # ======================================================================
    print("\n[8] Singleton Consistency")

    def _test_singleton_same():
        a = PlatformCompat()
        b = PlatformCompat()
        # Instances may differ, but platform should be identical.
        assert a.get_platform_name() == b.get_platform_name()

    def _test_module_functions_match():
        assert is_windows() == pc.is_windows()
        assert is_openmv() == pc.is_openmv()
        assert is_linux() == pc.is_linux()
        assert get_platform_name() == pc.get_platform_name()

    r.run("multiple instances report same platform", _test_singleton_same)
    r.run("module functions match singleton", _test_module_functions_match)

    # ======================================================================
    # Summary
    # ======================================================================
    r.summarize()
    return 0 if r.all_passed else 1


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    quick = "--quick" in sys.argv or "-q" in sys.argv
    code = run_tests(quick=quick)
    sys.exit(code)
