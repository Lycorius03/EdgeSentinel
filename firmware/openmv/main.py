# firmware/main.py -- OpenMV Cam H7 Plus 唯一入口
# 日常：OpenMV IDE 打开本文件 -> 改下方配置 -> Run 直接用（debug 打印 / collect 采集）。
# 烧录：调试满意后 Save open script to OpenMV Cam 存为 /flash/main.py，开机自启。
# 模块解析：H7 Plus 固件 sys.path 自动含 /flash、/sdcard、/rom 及各自 lib/ 子目录
#   （官方文档），模块放 /flash 根 或 /flash/lib 即可直接 import；下面仅防御性补充。
import sys

for _p in ("/flash", "/sdcard"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ============================ 运行配置（日常改这里）============================
RUN_MODE = "debug"      # heartbeat | debug | collect
SCENARIO = "smooth"     # smooth | occlusion | noise | switch | mixed
MODE = "synthetic"      # synthetic | real（real 需 int8 模型 + 红球微调）
RUN_ID = 1              # 采集轮次
PRINT_EVERY = 5         # 调试模式每 N 帧打印一行诊断
# =============================================================================


def main():
    # 按 RUN_MODE 分发：heartbeat 最小硬件测试；debug 只打印；collect 写 SD。
    if RUN_MODE == "heartbeat":
        from heartbeat import run as run_heartbeat
        run_heartbeat()
    else:
        from data_collector import run
        run(write_sd=(RUN_MODE == "collect"), scenario=SCENARIO, mode=MODE,
            run_id=RUN_ID, print_every=PRINT_EVERY)


if __name__ == "__main__":
    main()
