# firmware/board_config.py -- OpenMV Cam H7 Plus 硬件常量（单一来源）
# 运行环境: OpenMV H7 Plus (STM32H743VI, Cortex-M7 @ 480MHz, 无NPU, 32MB SDRAM)
# 运行模式/场景/轮次等"跑什么"的配置在 main.py 顶部（日常改那里直接 Run），
# 这里只放"硬件是什么"的常量与各入口的默认值。

# --- 硬件接口 ---
UART_NUM = 3          # UART3 -> P4(TX)/P5(RX)，按实际接线修改
BAUDRATE = 115200

# --- 图像 ---
IMG_W = 320           # QVGA 宽（cx_offset 以中心为 0，范围 [-160, 160]）
IMG_H = 240           # QVGA 高

# --- 模型（实机检测用；synthetic 调试不需要）---
# /flash 为 24MB 可读写 FAT（H7 Plus 官方文档），模型放 /flash/models 即可（无 SD 也可）。
MODEL_PATH = "/flash/models/st_yoloxn_192_int8.tflite"

# --- 红色阈值（OpenMV find_blobs 用 LAB 刻度 (Llo,Lhi,Ao,Ahi,Bo,Bhi)，L 0-100/A-B 有符号；
#    get_statistics 实测与 OpenCV LAB 换算一致（2026-08-20）。2026-08-23 板端标定（calib_lab.py，
#    红球居中 15 帧网格搜索）：A_lo 8→16、B_lo -2→0 收紧（100% 检出 + 平均候选 1.4，减少伪候选），
#    与 PC 端 cv_supplement 的 HSV 是两套刻度，切换目标需同时改两处 ---
RED_THRESH_1 = (12, 84, 16, 60, 0, 45)    # LAB 红球（2026-08-23 板端标定）
RED_THRESH_2 = (12, 84, 16, 60, 0, 45)    # LAB 占位（单阈值已覆盖，保留双阈值结构）

# --- 各入口默认值（data_collector.main / main.py 未显式给时用）---
DEFAULT_SCENARIO = "smooth"   # smooth | occlusion | noise | switch | mixed
DEFAULT_MODE = "synthetic"    # synthetic | real
DEFAULT_RUN_ID = 1
DEFAULT_PRINT_EVERY = 5
