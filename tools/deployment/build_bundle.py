# tools/build_bundle.py -- 把 firmware 7 个模块拼接为单文件自包含脚本（REPL 临时运行用）
# 目的: 红球数据集到位前的调试/实验，用 openmv_repl.py run 推送纯 RAM 运行，
#       不改动设备 flash（不部署、不烧录）。所有模块合入同一命名空间，
#       剔除跨模块 `from X import Y` 与各文件的 `if __name__ == "__main__"` 块。
# 用法:
#   python build_bundle.py --mode debug --scenario smooth --run-id 1 --print-every 5
#   python build_bundle.py --mode collect --scenario smooth --run-id 1 --print-every 100
#   python build_bundle.py --mode heartbeat
#   （输出到 build/openmv_bundle_main.py）
import argparse
import os
import re
import sys

FW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "firmware", "openmv")
MODULE_ORDER = [
    "board_config",     # 常量（无依赖）
    "camera",           # csi/sensor 封装
    "uart_protocol",    # 帧打包
    "scenarios",        # 场景 + GT
    "mini_pipeline",    # KF/规则/融合
    "heartbeat",        # 最小硬件测试
    "data_collector",   # 全链路主循环
]

FROM_IMPORT_RE = re.compile(r"^\s*from\s+[\w.]+\s+import\s+.+$")
IF_MAIN_RE = re.compile(r"^\s*if\s+__name__\s*==\s*['\"]__main__['\"]\s*:\s*$")


def strip_imports(src):
    """删除 `from X import Y` 行（含跨行括号续行），拼接后同命名空间直接可用"""
    out = []
    in_paren = False
    for line in src.splitlines():
        if in_paren:
            if ")" in line:
                in_paren = False
            continue
        s = line.strip()
        if s.startswith("from ") and "import" in s:
            # 跨行 import：( 未在本行闭合 → 进入括号跟踪
            if "(" in s and ")" not in s:
                in_paren = True
            continue
        out.append(line)
    return "\n".join(out)


def strip_main_blocks(src):
    """删除 `if __name__ == "__main__":` 及所属缩进块（拼接后不能各自执行）"""
    lines = src.splitlines()
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if IF_MAIN_RE.match(line):
            # 跳过后续所有缩进行（比该 if 更缩进）
            base_indent = len(line) - len(line.lstrip())
            j = i + 1
            while j < len(lines):
                if lines[j].strip() == "":
                    j += 1
                    continue
                indent = len(lines[j]) - len(lines[j].lstrip())
                if indent <= base_indent:
                    break
                j += 1
            i = j
            continue
        out.append(line)
        i += 1
    return "\n".join(out)


def load_module(name):
    path = os.path.join(FW_DIR, name + ".py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    return strip_main_blocks(strip_imports(src))


def make_entry(mode, scenario, run_id, print_every, base_dir=None):
    if mode == "heartbeat":
        return ("\n\n# --- 拼接入口 ---\n"
                "print('[Bundle] RUN_MODE=heartbeat')\n"
                "run_heartbeat()\n")
    entry = ("\n\n# --- 拼接入口 ---\n"
             "print('[Bundle] RUN_MODE=%s scenario=%s mode=%s run_id=%d print_every=%d')\n"
             % (mode, scenario, "synthetic", run_id, print_every))
    bd = ("base_dir='%s'" % base_dir) if base_dir else ""
    entry += ("run(write_sd=%s, scenario='%s', mode='%s', run_id=%d, print_every=%d%s)\n"
              % ("True" if mode == "collect" else "False", scenario,
                 "synthetic", run_id, print_every, (", " + bd) if bd else ""))
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="debug",
                    choices=["heartbeat", "debug", "collect", "usb_capture", "visualize"])
    ap.add_argument("--scenario", default="smooth",
                    choices=["smooth", "occlusion", "noise", "switch", "mixed"])
    ap.add_argument("--run-id", type=int, default=1)
    ap.add_argument("--ablate", default=None, choices=["none"],
                    help="usb_capture 消融：none=所有模块全关（flags=0x00 对照）")
    ap.add_argument("--print-every", type=int, default=5)
    ap.add_argument("--output", default=None)
    ap.add_argument("--base-dir", default=None,
                    help="collect 模式写入目录（默认 /sdcard/experiments；红球到位前无 SD 用 /flash/experiments）")
    ap.add_argument("--emit-modules", action="store_true",
                    help="生成剥离后的独立模块文件到 build/modules/ + 入口，供 openmv_repl run_modules 逐模块 exec")
    args = ap.parse_args()

    if args.emit_modules:
        mod_dir = os.path.join(os.path.dirname(__file__), "..", "build", "modules")
        os.makedirs(mod_dir, exist_ok=True)
        mod_files = []
        for name in MODULE_ORDER:
            src = load_module(name)
            # 过滤掉 heartbeat/data_collector 里与入口无关的大块？不，全部保留（纯定义）
            path = os.path.join(mod_dir, name + ".py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
            mod_files.append(path)
        # 入口文件：按模式生成
        if args.mode == "heartbeat":
            entry = ("# entry: heartbeat\n"
                     "print('[ENTRY] RUN_MODE=heartbeat')\n"
                     "run()\n")
            mods_for_entry = ["board_config", "camera", "uart_protocol", "heartbeat"]
        elif args.mode == "visualize":
            # 画面叠加可视化：全链路 + 检测框/GT/数据文本 + UART 发送 + 叠加帧 hex 直传。
            entry = ("# entry: visualize\n"
                     "import time, gc, binascii, math\n"
                     "print('[ENTRY] RUN_MODE=visualize scenario=%s run=%d')\n"
                     % (args.scenario, args.run_id))
            entry += ("uart = pyb.UART(UART_NUM, BAUDRATE, timeout_char=1000)\n"
                      "cam = init_camera()\n"
                      "cfg = ExperimentConfig(scenario='%s', mode='synthetic', run_id=%d)\n"
                      % (args.scenario, args.run_id))
            entry += ("scen = ScenarioConfig(name='%s', mode='synthetic')\n" % args.scenario)
            entry += ("state = FrameState()\nkf = MiniKF()\nrules = MiniRules()\n"
                      "frame_count = 0\nfps_avg = 0.0\nt_last = time.ticks_ms()\n"
                      "try:\n"
                      "    while True:\n"
                      "        t0 = time.ticks_ms()\n"
                      "        img = snapshot(cam)\n"
                      "        m = collect_metrics(img, scen, cfg, state, kf, rules, t0)\n"
                      "        frame_count += 1\n"
                      "        dt = max(time.ticks_diff(time.ticks_ms(), t_last), 1)\n"
                      "        fps_avg = 0.9*fps_avg + 0.1*(1000.0/dt)\n"
                      "        t_last = time.ticks_ms()\n"
                      "        # --- 检测框（KF 跟踪位置 + area 尺寸）---\n"
                      "        cx, cy = m['kalman_cx'], m['kalman_cy']\n"
                      "        area = m['area']\n"
                      "        side = int(math.sqrt(area)) if area > 0 else 24\n"
                      "        if m['detected']:\n"
                      "            img.draw_rectangle((int(cx-side//2), int(cy-side//2), side, side), color=(0,255,0), thickness=2)\n"
                      "        else:\n"
                      "            img.draw_cross((int(cx), int(cy)), color=(255,0,0))\n"
                      "        img.draw_circle((int(m['gt_cx']), int(m['gt_cy']), 6), color=(0,0,255), thickness=1)\n"
                      "        frame_bytes = pack_frame(m['cx_offset'], m['detected'], m['area'])\n"
                      "        uart.write(frame_bytes)\n"
                      "        uart_hex = binascii.hexlify(frame_bytes).decode()\n"
                      "        img.draw_string((3, 3), 'FPS:%.0f cx:%+d det:%d area:%d' % (fps_avg, m['cx_offset'], m['detected'], m['area']), color=(255,255,0), scale=1)\n"
                      "        img.draw_string((3, 15), 'UART:%s' % uart_hex, color=(255,255,0))\n"
                      "        img.draw_string((3, 27), 'NIS:%.1f conf:%.2f FSM:%d' % (m['nis'], m['final_confidence'], m['fsm_state']), color=(255,255,0))\n"
                      "        # --- 叠加帧 hex 直传 ---\n"
                      "        jpeg = img.compress(quality=70)\n"
                      "        hx = binascii.hexlify(jpeg).decode()\n"
                      "        print('FRAME:' + str(len(jpeg)))\n"
                      "        for k in range(0, len(hx), 2000):\n"
                      "            print('JPEG:' + hx[k:k+2000])\n"
                      "        print('FRAMEEND')\n"
                      "        gc.collect()\n"
                      "except KeyboardInterrupt:\n"
                      "    pass\n"
                      "print('[VIS] done frames=%d' % frame_count)\n")
            mods_for_entry = ["board_config", "camera", "uart_protocol",
                              "scenarios", "mini_pipeline", "data_collector"]
        elif args.mode == "usb_capture":
            # USB VCP 直传 PC：攒批把帧记录 hex 输出（不写设备文件系统）。
            entry = ("# entry: usb_capture\n"
                     "import time, gc, binascii\n"
                     "print('[ENTRY] RUN_MODE=usb_capture scenario=%s run=%d')\n"
                     % (args.scenario, args.run_id))
            flags_kw = ""
            if args.ablate == "none":
                flags_kw = (", enable_kf=False, enable_symbolic=False, "
                            "enable_gating=False, enable_gain=False, enable_oru=False")
            entry += ("uart = pyb.UART(UART_NUM, BAUDRATE, timeout_char=1000)\n"
                      "cam = init_camera()\n"
                      "cfg = ExperimentConfig(scenario='%s', mode='synthetic', run_id=%d%s)\n"
                      % (args.scenario, args.run_id, flags_kw))
            entry += ("scen = ScenarioConfig(name='%s', mode='synthetic')\n" % args.scenario)
            entry += ("state = FrameState()\nkf = MiniKF()\nrules = MiniRules()\n"
                      "frame_count = 0\nbuf = bytearray()\nstart = time.ticks_ms()\n"
                      "try:\n"
                      "    while True:\n"
                      "        t0 = time.ticks_ms()\n"
                      "        img = snapshot(cam)\n"
                      "        m = collect_metrics(img, scen, cfg, state, kf, rules, t0)\n"
                      "        frame_count += 1\n"
                      "        buf += pack_record(m)\n"
                      "        if frame_count % 50 == 0:\n"
                      "            print('HEX:' + binascii.hexlify(bytes(buf)).decode())\n"
                      "            buf = bytearray()\n"
                      "            gc.collect()\n"
                      "        uart.write(pack_frame(m['cx_offset'], m['detected'], m['area']))\n"
                      "except KeyboardInterrupt:\n"
                      "    pass\n"
                      "if buf:\n"
                      "    print('HEX:' + binascii.hexlify(bytes(buf)).decode())\n"
                      "print('[USBCAP] done frames=%d' % frame_count)\n")
            mods_for_entry = ["board_config", "camera", "uart_protocol",
                              "scenarios", "mini_pipeline", "data_collector"]
        else:
            entry = ("# entry: debug/collect\n"
                     "print('[ENTRY] RUN_MODE=%s scenario=%s mode=synthetic run_id=%d print_every=%d')\n"
                     % (args.mode, args.scenario, args.run_id, args.print_every))
            bd = ("base_dir='%s'" % args.base_dir) if args.base_dir else ""
            entry += ("run(write_sd=%s, scenario='%s', mode='synthetic', run_id=%d, print_every=%d%s)\n"
                      % ("True" if args.mode == "collect" else "False",
                         args.scenario, args.run_id, args.print_every,
                         (", " + bd) if bd else ""))
            mods_for_entry = ["board_config", "camera", "uart_protocol",
                              "scenarios", "mini_pipeline", "data_collector"]
        entry_path = os.path.join(mod_dir, "_entry.py")
        with open(entry_path, "w", encoding="utf-8") as f:
            f.write(entry)
        ordered = [os.path.join(mod_dir, m + ".py") for m in mods_for_entry] + [entry_path]
        print("MODULE_FILES:")
        for p in ordered:
            print("  " + p)
        print("RUN: python tools/device/openmv_repl.py run_modules " + " ".join(ordered))
        return

    parts = []
    header = ("# Auto-generated by tools/build_bundle.py -- 单文件自包含拼接，REPL 临时运行（不烧录）。\n"
              "# RUN_MODE=%s SCENARIO=%s MODE=synthetic RUN_ID=%d PRINT_EVERY=%d\n"
              % (args.mode, args.scenario, args.run_id, args.print_every))
    parts.append(header)
    parts.append("import sys\nfor _p in ('/flash', '/sdcard'):\n"
                 "    if _p not in sys.path:\n        sys.path.insert(0, _p)\n")
    for name in MODULE_ORDER:
        parts.append("\n# ===================== module: %s =====================" % name)
        parts.append(load_module(name))

    entry = make_entry(args.mode, args.scenario, args.run_id, args.print_every, args.base_dir)
    # data_collector 的 run 已在命名空间；heartbeat 的 run 别名 run_heartbeat
    entry = entry.replace("run_heartbeat()", "run()") if args.mode == "heartbeat" else entry
    parts.append(entry)

    script = "\n".join(parts)
    out_path = args.output or os.path.join(os.path.dirname(__file__),
                                           "..", "..", "build", "openmv_bundle_main.py")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(script)
    print("bundle written: %s (%d bytes, %d lines)" % (out_path, len(script), script.count("\n")))


if __name__ == "__main__":
    main()
