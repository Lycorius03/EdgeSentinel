# EdgeSentinel common.platform_compat — Cross-platform compatibility layer for Windows dev (Python 3.11, CUDA, PyTorch, OpenCV), OpenMV MicroPython (TFLite, image, uart, pyb, ~1MB SRAM), and Linux server (headless, AutoDL) targets.

from __future__ import annotations

import sys
from typing import Any, Tuple, Union

# Module-level platform constants.

WINDOWS = "windows"
OPENMV = "openmv"
LINUX = "linux"

_VALID_PLATFORMS = frozenset({WINDOWS, OPENMV, LINUX})

# Detection helpers.

def _detect_platform() -> str:
    # Auto-detect execution environment: checks OpenMV firmware first (MicroPython exposes pyb/ml/image/uart modules; CPython never has these), then sys.platform for win32, else LINUX. Returns WINDOWS, OPENMV, or LINUX.
    try:
        import pyb        # type: ignore[import-untyped]
        import ml         # type: ignore[import-untyped]
        return OPENMV
    except ImportError:
        pass

    if sys.platform == "win32":
        return WINDOWS

    return LINUX


_CURRENT_PLATFORM: str = _detect_platform()

# PlatformCompat class.

class PlatformCompat:
    # Cross-platform abstraction providing safe feature probes and adapters. Usage: pc = PlatformCompat(); if pc.supports_cuda(): ...; img = pc.opencv_imread_safe("frame.jpg")

    def __init__(self) -> None:
        self._platform: str = _CURRENT_PLATFORM
        # Cache capability checks so they only run once.
        self._cuda_available: Union[bool, None] = None
        self._opencv_available: Union[bool, None] = None
        self._ram_available_kb: Union[int, None] = None

    # -- platform queries ---------------------------------------------------

    def is_windows(self) -> bool:
        # Return True iff running on Windows (Python 3.11 dev machine).
        return self._platform == WINDOWS

    def is_openmv(self) -> bool:
        # Return True iff running on OpenMV MicroPython firmware.
        return self._platform == OPENMV

    def is_linux(self) -> bool:
        # Return True iff running on Linux (headless server).
        return self._platform == LINUX

    def get_platform_name(self) -> str:
        # Return the platform constant string: 'windows', 'openmv', or 'linux'.
        return self._platform

    # -- capability probes --------------------------------------------------

    def available_ram_kb(self) -> int:
        # Return estimated available RAM in KB. WINDOWS ~16GB, LINUX ~32GB, OPENMV ~1MB SRAM. On OpenMV uses gc.mem_free(); on CPython uses psutil or conservative 4GB fallback.
        if self._ram_available_kb is not None:
            return self._ram_available_kb

        if self.is_openmv():
            import gc   # type: ignore[import-untyped]
            self._ram_available_kb = gc.mem_free() // 1024
            return self._ram_available_kb

        # CPython path: try psutil, fall back to a reasonable estimate.
        try:
            import psutil
            vm = psutil.virtual_memory()
            self._ram_available_kb = vm.available // 1024
        except ImportError:
            # Conservative fallback: assume at least 4 GB available.
            self._ram_available_kb = 4 * 1024 * 1024  # 4 GB in KB
        return self._ram_available_kb

    def supports_cuda(self) -> bool:
        # Return True if CUDA is usable (Windows only in practice).
        if self._cuda_available is not None:
            return self._cuda_available

        if self.is_openmv():
            self._cuda_available = False
            return False

        try:
            import torch
            self._cuda_available = torch.cuda.is_available()
        except ImportError:
            self._cuda_available = False
        return self._cuda_available

    def supports_opencv(self) -> bool:
        # Return True if OpenCV (cv2) is importable.
        if self._opencv_available is not None:
            return self._opencv_available

        if self.is_openmv():
            # OpenMV does not have cv2; it has the ``image`` module instead.
            self._opencv_available = False
            return False

        try:
            import cv2   # type: ignore[import-untyped]
            self._opencv_available = True
        except ImportError:
            self._opencv_available = False
        return self._opencv_available

    # -- platform-specific adapters -----------------------------------------

    def opencv_imread_safe(self, path: str) -> "Any":
        # Read an image from path. WINDOWS/LINUX: cv2.imread(path); OPENMV: image.Image(path) (bmp/pgm/ppm only, no JPEG on stock firmware). Raises FileNotFoundError if path missing, RuntimeError if no backend available.
        if self.is_openmv():
            import image   # type: ignore[import-untyped]
            return image.Image(path)
        else:
            import cv2                   # type: ignore[import-untyped]
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {path}")
            return img

    def json_dumps_safe(self, obj: Any) -> str:
        # Serialize obj to JSON, handling platform-specific types. On MicroPython uses ujson.dumps (no default kwarg); on CPython uses json.dumps with custom encoder for numpy scalars, arrays, and bytes.
        if self.is_openmv():
            import ujson   # type: ignore[import-untyped]
            return ujson.dumps(obj)
        else:
            import json
            import numpy as np

            class _SafeEncoder(json.JSONEncoder):
                # JSON encoder that handles numpy types transparently.

                def default(self, o: Any) -> Any:
                    if isinstance(o, (np.integer,)):
                        return int(o)
                    if isinstance(o, (np.floating,)):
                        return float(o)
                    if isinstance(o, np.ndarray):
                        return o.tolist()
                    if isinstance(o, np.bool_):
                        return bool(o)
                    if isinstance(o, bytes):
                        return o.decode("utf-8", errors="replace")
                    return super().default(o)

            return json.dumps(obj, cls=_SafeEncoder, ensure_ascii=False)

    def timestamp_now(self) -> float:
        # Return monotonically-increasing timestamp in seconds. WINDOWS/LINUX: time.time(); OPENMV: utime.ticks_ms()/1000.0 (wraps at ~298h, fine for single-flight durations). Do NOT compare across platforms.
        if self.is_openmv():
            import utime   # type: ignore[import-untyped]
            return utime.ticks_ms() / 1000.0
        else:
            import time
            return time.time()

    def path_join_safe(self, *parts: str) -> str:
        # Join path components for current OS. OpenMV uses POSIX '/', Windows uses backslash. Returns a joined path string.
        if not parts:
            return ""
        if self.is_openmv():
            # MicroPython / OpenMV always uses POSIX paths.
            return "/".join(p.strip("/") for p in parts if p)
        else:
            import os
            return os.path.join(*parts)

# Module-level convenience singleton. Recommended: use a single PlatformCompat instance everywhere.

_platform_instance: PlatformCompat = None   # type: ignore[assignment]


def get_platform() -> PlatformCompat:
    # Return (and lazily create) the module-level PlatformCompat singleton. Usage: pc = get_platform(); print(pc.get_platform_name())
    global _platform_instance
    if _platform_instance is None:
        _platform_instance = PlatformCompat()
    return _platform_instance

# Module-level convenience functions (delegate to singleton).

def is_windows() -> bool:
    # True on Windows dev machine. Delegates to get_platform().
    return get_platform().is_windows()


def is_openmv() -> bool:
    # True on OpenMV MicroPython device. Delegates to get_platform().
    return get_platform().is_openmv()


def is_linux() -> bool:
    # True on Linux headless server. Delegates to get_platform().
    return get_platform().is_linux()


def get_platform_name() -> str:
    # Return current platform constant string.
    return get_platform().get_platform_name()


def available_ram_kb() -> int:
    # Return available RAM in KB for the current platform.
    return get_platform().available_ram_kb()


def supports_cuda() -> bool:
    # Return True if CUDA is usable.
    return get_platform().supports_cuda()


def supports_opencv() -> bool:
    # Return True if OpenCV (cv2) is importable.
    return get_platform().supports_opencv()


def opencv_imread_safe(path: str) -> "Any":
    # Read an image from path, safe on all platforms.
    return get_platform().opencv_imread_safe(path)


def json_dumps_safe(obj: Any) -> str:
    # Serialize obj to JSON, handling numpy/MicroPython types.
    return get_platform().json_dumps_safe(obj)


def timestamp_now() -> float:
    # Return a platform-appropriate timestamp in seconds.
    return get_platform().timestamp_now()


def path_join_safe(*parts: str) -> str:
    # Join path components for the current OS.
    return get_platform().path_join_safe(*parts)
