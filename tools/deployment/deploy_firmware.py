# tools/deploy_firmware.py -- OpenMV H7 Plus 部署打包
# 布局（依据官方文档：/flash 为 24MB 可读写；固件 sys.path 自动含 /flash、/sdcard 及 lib/）：
#   /flash/main.py        唯一入口（烧录目标）
#   /flash/lib/*.py       全部模块（sys.path 自动包含，无需手动插入）
#   /sdcard/experiments/  data_collector 采集输出（SD 到位后）
# 用户把打包产物"内容"拖进 OpenMV U 盘根目录（= /flash）即可。
# NN 已移除（2026-08-21）：不再打包 /flash/models/ 模型目录。
# 用法：
#   python tools/deploy_firmware.py                 # 打包到 build/openmv_bundle/
#   python tools/deploy_firmware.py --board D:\     # 直接复制到已挂载的 OpenMV U 盘
#   python tools/deploy_firmware.py --flash-only    # 同上（无 SD 也是这个布局，仅改输出目录名）
import argparse
import shutil
import sys
from pathlib import Path

import yaml

# 项目根（本文件在 tools/ 下）
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIRMWARE_DIR = _PROJECT_ROOT / "firmware" / "openmv"
MODELS_DIR = _PROJECT_ROOT / "models"
DEFAULT_OUT = _PROJECT_ROOT / "build" / "openmv_bundle"
MANIFEST_PATH = FIRMWARE_DIR / "deployment_manifest.yaml"


def _load_manifest() -> dict:
    """Load the single firmware deployment manifest."""
    with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle) or {}
    if not isinstance(manifest, dict):
        raise ValueError("firmware deployment manifest must be a mapping")
    return manifest


_MANIFEST = _load_manifest()

# /flash/lib 模块（由 firmware/openmv/deployment_manifest.yaml 维护）
MODULE_FILES = list(_MANIFEST.get("modules", []))
FLASH_FILE = str(_MANIFEST.get("entrypoint", "main.py"))
MODELS = list(_MANIFEST.get("models", []))


def deploy(target_dir, firmware_dir=None, models_dir=None):
    # 生成 /flash 部署包：main.py 在根、模块在 lib/、模型在 models/。
    # 用户把包内全部内容拖进 OpenMV U 盘根目录（= /flash）即完成部署。
    # 返回 manifest dict：modules / flash / model / target。
    target = Path(target_dir)
    firmware_dir = Path(firmware_dir) if firmware_dir else FIRMWARE_DIR
    models_dir = Path(models_dir) if models_dir else MODELS_DIR

    lib_dir = target / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    # 1. 模块 -> lib/
    copied = []
    for name in MODULE_FILES:
        src = firmware_dir / name
        if src.exists():
            shutil.copy2(src, lib_dir / name)
            copied.append(name)
        else:
            print("[deploy] WARNING: missing module %s" % name)

    # 2. main.py -> 根（烧录目标）
    shutil.copy2(firmware_dir / FLASH_FILE, target / FLASH_FILE)

    # 3. 模型 -> models/（NN 已移除，MODELS 为空，此步无操作）
    model_copied = None
    for m in MODELS:
        models_out = target / "models"
        models_out.mkdir(parents=True, exist_ok=True)
        src_model = models_dir / m
        if src_model.exists():
            shutil.copy2(src_model, models_out / m)
            model_copied = m
        else:
            print("[deploy] WARNING: missing model %s (synthetic 调试可忽略)" % m)

    # 4. 部署清单（放 lib/ 下，板上可查）
    manifest_lines = [
        "UDCAT OpenMV H7 Plus deployment manifest",
        "flash:   /flash/main.py      (唯一烧录文件)",
        "modules: /flash/lib/  -> %s" % ", ".join(copied),
        "data:    /sdcard/experiments/ (SD 到位后 data_collector 采集输出)",
        "boot:    main.py 顶部 RUN_MODE 分发 (heartbeat|debug|collect), IDE Run 即用",
    ]
    (lib_dir / "DEPLOY_MANIFEST.txt").write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8")

    return {
        "modules": copied,
        "flash": FLASH_FILE,
        "model": model_copied,
        "target": str(target),
    }


def _print_manifest(manifest):
    print("[deploy] target=%s" % manifest["target"])
    print("[deploy] flash:  /flash/%s" % manifest["flash"])
    print("[deploy] modules:/flash/lib/ -> %s" % ", ".join(manifest["modules"]))
    print("[deploy] model:  /flash/models/ -> %s" % manifest["model"])
    print("[deploy] done. 把包内全部内容拖进 OpenMV U 盘根目录（= /flash），IDE Run main.py 即用。")


def main():
    parser = argparse.ArgumentParser(description="EdgeSentinel OpenMV H7 Plus 部署打包")
    parser.add_argument("--out", default=None, help="输出目录（默认 deploy/openmv_bundle/）")
    parser.add_argument("--board", default=None,
                        help="已挂载的 OpenMV U 盘根目录（直接复制到板端）")
    parser.add_argument("--flash-only", action="store_true",
                        help="无 SD 卡：布局与默认相同，仅默认输出目录改为 deploy/openmv_flash/")
    args = parser.parse_args()

    if args.board:
        out = Path(args.board)
    elif args.flash_only:
        out = Path(args.out) if args.out else DEFAULT_OUT.with_name("openmv_flash")
    else:
        out = Path(args.out) if args.out else DEFAULT_OUT

    manifest = deploy(str(out))
    _print_manifest(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
