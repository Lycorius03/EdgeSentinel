# tools/deploy_modules.py -- 部署 firmware 模块到设备 /flash/lib（供插件 script_run import）
# 用法: python deploy_modules.py [COM9]
# 用 REPL 把 build/modules/*.py 写到 /flash/lib/（5.0.0 /flash 可写，不烧固件）。
import base64
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.device.openmv_repl import open_ser, raw_enter, raw_exec

_FIRMWARE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "firmware", "openmv")
with open(os.path.join(_FIRMWARE_DIR, "deployment_manifest.yaml"), "r", encoding="utf-8") as _handle:
    _MANIFEST = yaml.safe_load(_handle) or {}
MODULES = [os.path.splitext(name)[0] for name in _MANIFEST.get("modules", [])]
# 部署完整版（保留 from import），供插件/IDE 以 import 方式加载。
# 注意: 不能用 build/modules 剥离版（它删除了 from import，仅适用于拼接 exec）。
# NN 已移除（2026-08-21）：yolox_detect/oosm 归档，不再部署；data_collector/record_sequence 已加导入保护。
MOD_DIR = _FIRMWARE_DIR


def deploy():
    ser = open_ser()
    if not raw_enter(ser):
        print("[DEPLOY] 无法进入 raw REPL")
        ser.close()
        return 1
    # 确保 /flash/lib 存在
    out = raw_exec(ser, "import os\ntry: os.mkdir('/flash/lib')\nexcept OSError: pass\nprint('LIB OK:', os.listdir('/flash'))", timeout=15)
    sys.stdout.write(out)
    for name in MODULES:
        path = os.path.join(MOD_DIR, name + ".py")
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        b64 = base64.b64encode(src.encode("utf-8")).decode("ascii")
        # 分块写入：避免单条字符串字面量超过 MicroPython parser 限制
        CHUNK = 6000  # 每块 base64 字符数（约 4.5KB 原始）
        chunks = [b64[i:i + CHUNK] for i in range(0, len(b64), CHUNK)]
        for i, c in enumerate(chunks):
            mode = "wb" if i == 0 else "ab"
            code = ("import binascii\n"
                    "f = open('/flash/lib/%s.py', '%s')\n"
                    "f.write(binascii.a2b_base64('%s'))\n"
                    "f.close()\n" % (name, mode, c))
            out = raw_exec(ser, code, timeout=30)
            if "Traceback" in out:
                sys.stdout.write(out)
        code = ("import os\nprint('DEPLOY %s:', os.stat('/flash/lib/%s.py')[6], 'bytes')\n"
                % (name, name))
        out = raw_exec(ser, code, timeout=15)
        sys.stdout.write(out)
    ser.close()
    print("[DEPLOY] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(deploy())
