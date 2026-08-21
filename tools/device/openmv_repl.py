# tools/openmv_repl.py -- 通过 OpenMV USB VCP 的 MicroPython REPL 交互（临时运行，不烧录）
# 使用 raw REPL 协议（与 OpenMV IDE 相同）推送脚本执行，绕过 MCP server 的
# 固件版本检查（4.5.0 < 4.5.6）。不修改设备 flash，纯 RAM 运行。
# 用法:
#   python openmv_repl.py probe                         # 探测设备 + 系统信息
#   python openmv_repl.py ls [/flash]                   # 列目录
#   python openmv_repl.py cmd '<code>'                  # 执行任意代码
#   python openmv_repl.py run <script.py> [seconds]     # 运行脚本 N 秒后自动中断
#   python openmv_repl.py stop                          # 中断当前脚本
# 端口默认 COM4，可用环境变量 OPENMV_PORT 覆盖。
import os
import sys
import time
import serial

PORT = os.environ.get("OPENMV_PORT", "COM4")
BAUD = 115200


def open_ser(timeout=0.3):
    return serial.Serial(PORT, BAUD, timeout=timeout)


def read_all(ser, wait=0.4):
    """读取串口当前可用数据，等待 wait 秒"""
    buf = b""
    end = time.time() + wait
    while time.time() < end:
        n = ser.in_waiting
        if n:
            buf += ser.read(n)
        else:
            time.sleep(0.05)
    return buf


def raw_enter(ser, retries=3):
    """退出 raw/进入 raw REPL，返回是否就绪。
    先 Ctrl-B 退出任何 raw 态 -> Ctrl-C 中断 -> Ctrl-A 进入 raw REPL。"""
    for _ in range(retries):
        try:
            ser.reset_input_buffer()
            ser.write(b"\x02")          # Ctrl-B 退出 raw REPL（若有）
            time.sleep(0.2)
            ser.reset_input_buffer()
            ser.write(b"\x03")          # Ctrl-C 中断当前脚本
            time.sleep(0.4)
            ser.reset_input_buffer()
            ser.write(b"\x01")          # Ctrl-A 进入 raw REPL
            time.sleep(0.4)
            out = read_all(ser, 0.7)
            if b"raw REPL" in out:
                return True
        except Exception:
            time.sleep(0.2)
    return False


def raw_exec(ser, code, timeout=30):
    """在 raw REPL 中执行代码，阻塞读取直到结束（OK/Traceback + 结束符）。返回输出字符串。"""
    ser.write(code.encode())
    ser.write(b"\r\n")
    ser.write(b"\x04")                  # Ctrl-D 执行
    buf = b""
    last = time.time()
    while True:
        n = ser.in_waiting
        if n:
            chunk = ser.read(n)
            buf += chunk
            last = time.time()
        else:
            time.sleep(0.05)
        if time.time() - last > timeout:
            break
        # 结束标记：执行完成回到 raw REPL（> 提示符前有 \x04\x04）
        if b"\x04\x04>" in buf:
            break
    return buf.decode("utf-8", errors="replace")


def run_script_file(script_path, seconds=None):
    """运行脚本文件（raw REPL 推送，RAM 执行）。seconds 给定时到点发 Ctrl-C 中断。"""
    with open(script_path, "rb") as f:
        script = f.read().decode("utf-8", errors="replace")
    ser = open_ser()
    if not raw_enter(ser):
        print("[REPL] 无法进入 raw REPL")
        ser.close()
        return 1
    ser.write(script.encode())
    ser.write(b"\r\n")
    ser.write(b"\x04")                  # Ctrl-D 执行
    buf = b""
    last = time.time()
    start = time.time()
    done = False
    while True:
        n = ser.in_waiting
        if n:
            chunk = ser.read(n)
            buf += chunk
            last = time.time()
            try:
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
            except Exception:
                pass
        else:
            time.sleep(0.05)
        if b"\x04\x04>" in buf:         # raw REPL 执行结束标记
            done = True
            break
        if seconds is not None and time.time() - start > seconds:
            # 到点：Ctrl-C 中断（OpenMV IDE Stop 同款）
            ser.write(b"\x03")
            time.sleep(0.3)
            break
        if seconds is None and time.time() - last > 3.0:
            done = True
            break
    if not done:
        time.sleep(0.5)
        # 读取中断后的残余输出
        tail = read_all(ser, 0.6)
        sys.stdout.write(tail.decode("utf-8", errors="replace"))
    ser.close()
    return 0


def run_cmd(code):
    ser = open_ser()
    if not raw_enter(ser):
        print("[REPL] 无法进入 raw REPL")
        ser.close()
        return
    out = raw_exec(ser, code, timeout=15)
    sys.stdout.write(out)
    ser.close()


def probe():
    ser = open_ser()
    if not raw_enter(ser):
        print("[REPL] 无法进入 raw REPL")
        ser.close()
        return
    info = (
        "import os, sys, gc\n"
        "print('--- OPENMV PROBE ---')\n"
        "print('version:', sys.version)\n"
        "print('platform:', sys.platform)\n"
        "print('flash free:', os.statvfs('/flash')[0] * os.statvfs('/flash')[2], 'bytes')\n"
        "try:\n"
        "    import csi\n    print('csi: available')\n"
        "except Exception:\n    print('csi: NOT available')\n"
        "try:\n"
        "    import sensor\n    print('sensor: available')\n"
        "except Exception:\n    print('sensor: NOT available')\n"
        "try:\n"
        "    import pyb\n    print('pyb: available, board:', pyb.Platform())\n"
        "except Exception as e:\n    print('pyb err:', e)\n"
        "print('root:', os.listdir('/'))\n"
        "try:\n    print('flash:', os.listdir('/flash'))\n"
        "except Exception as e:\n    print('flash err:', e)\n"
        "try:\n    print('flash/lib:', os.listdir('/flash/lib'))\n"
        "except Exception as e:\n    print('flash/lib err:', e)\n"
        "print('--- PROBE DONE ---')\n"
    )
    out = raw_exec(ser, info, timeout=15)
    sys.stdout.write(out)
    ser.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    action = sys.argv[1]
    if action == "probe":
        probe()
    elif action == "ls":
        path = sys.argv[2] if len(sys.argv) > 2 else "/"
        run_cmd("import os\nprint(os.listdir('%s'))\n" % path)
    elif action == "cmd":
        run_cmd(sys.argv[2])
    elif action == "run":
        script_path = sys.argv[2]
        seconds = float(sys.argv[3]) if len(sys.argv) > 3 else None
        sys.exit(run_script_file(script_path, seconds))
    elif action == "run_modules":
        # 逐个推送模块源码到 raw REPL 执行定义，最后一个文件作为入口执行。
        # 纯 RAM，不改动设备 flash。
        # 入口（最后一个文件）运行上限：OPENMV_RUN_SECONDS（默认 15），到点 Ctrl-C。
        files = sys.argv[2:]
        run_secs = float(os.environ.get("OPENMV_RUN_SECONDS", "15"))
        ser = open_ser()
        if not raw_enter(ser):
            print("[REPL] 无法进入 raw REPL")
            ser.close()
            sys.exit(1)
        start = time.time()
        for idx, path in enumerate(files):
            with open(path, "rb") as f:
                code = f.read().decode("utf-8", errors="replace")
            print("\n=== EXEC: %s ===" % path)
            ser.write(code.encode())
            ser.write(b"\r\n")
            ser.write(b"\x04")
            out = b""
            is_entry = (idx == len(files) - 1)
            last = time.time()
            while True:
                n = ser.in_waiting
                if n:
                    out += ser.read(n)
                    last = time.time()
                else:
                    time.sleep(0.05)
                if b"\x04\x04>" in out:
                    break                       # 普通模块执行结束
                if is_entry and time.time() - start > run_secs:
                    ser.write(b"\x03")          # 入口限时到点：Ctrl-C
                    time.sleep(0.3)
                    break
                if not is_entry and time.time() - last > 10:
                    break                       # 普通模块异常挂起兜底
                if time.time() - start > 180:
                    break
            sys.stdout.write(out.decode("utf-8", errors="replace"))
        ser.close()
    elif action == "stop":
        ser = open_ser()
        ser.write(b"\x03")
        time.sleep(0.3)
        out = read_all(ser, 0.5)
        print(out.decode("utf-8", errors="replace"))
        ser.close()
    else:
        print(__doc__)
