# 模块名: tools._pull_bin
# 功能: 从 SD 卡拉取 frame.bin 到 PC（验证采集数据完整性）
# 所属系统: EdgeSentinel — 调试工具
# 创建日期: 2026-08-20
# 最后修改: 2026-08-20
# 用法: python _pull_bin.py [run_id] [out.bin]
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools.device.openmv_repl import open_ser, raw_enter, raw_exec

run_id = sys.argv[1] if len(sys.argv) > 1 else "4"
out = sys.argv[2] if len(sys.argv) > 2 else ".tmp/run_%s.bin" % run_id
ser = open_ser()
if not raw_enter(ser):
    print("[PULL] 无法进入 raw REPL")
    ser.close()
    sys.exit(1)
code = ("import binascii\n"
        "d=open('/sdcard/record/run_%s/frame.bin','rb').read()\n"
        "print(binascii.hexlify(d).decode())\n" % run_id)
out_txt = raw_exec(ser, code, timeout=60)
ser.close()
hex_s = re.sub(r"[^0-9a-fA-F]", "", out_txt)
os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
with open(out, "wb") as f:
    f.write(bytes.fromhex(hex_s))
print("[PULL] %s -> %s (%d bytes)" % (run_id, out, len(hex_s) // 2))
