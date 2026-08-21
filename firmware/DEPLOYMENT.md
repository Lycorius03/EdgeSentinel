# OpenMV Cam H7 Plus 部署手册

> 目标硬件：**OpenMV Cam H7 Plus**（STM32H743，Cortex-M7 @ 480MHz，OV5640 5MP 传感器）。
> 依据官方文档（v5.0.0）：**/flash 为 24MB 可读写**；microSD 挂载于 **/sdcard**；固件 `sys.path` 自动含 `/flash`、`/sdcard`、`/rom` 及各自 `lib/` 子目录。
> 日常使用直接 OpenMV IDE 打开 `main.py` 改配置 Run；烧录是最后一步。

---

## 1. 目录布局（板端）

```text
/flash/                       # 24MB 可读写（官方文档）
  main.py                     # 唯一入口（烧录目标）
  lib/*.py                    # 全部模块（sys.path 自动包含，无需手动插入）
  models/*.tflite             # int8 模型（24MB 放得下，无 SD 也可）
/sdcard/                      # microSD（SD 到位后自动挂载）
  experiments/<ts>/frame.bin  # data_collector 采集输出
```

| 位置 | 文件 | 说明 |
| --- | --- | --- |
| `/flash/main.py` | `main.py` | **唯一入口**。顶部 RUN_MODE/SCENARIO 配置，IDE Run 即用；烧录目标 |
| `/flash/lib/` | `board_config.py` 等 7 个模块 | 全部算法/接口/场景代码（见下） |
| `/flash/models/` | `st_yoloxn_192_int8.tflite` | int8 量化模型（实机检测用） |
| `/sdcard/experiments/` | `frame.bin` | 采集数据，PC 端 `tools/sd_parser.py` 解析 |

模块清单（7 个，`tools/deploy_firmware.py` 打包到 lib/）：

| 模块 | 职责 |
| --- | --- |
| `board_config.py` | 硬件常量（UART/图像/模型路径）+ 各入口默认值 |
| `camera.py` | 摄像头统一封装：**csi（H7 Plus v5.0.0）优先、sensor 旧固件回退** |
| `uart_protocol.py` | UART 7 字节三元组打包/解析（冻结接口） |
| `scenarios.py` | 5 种受控场景 + Ground Truth |
| `mini_pipeline.py` | 无 numpy 全链路：KF/门控/规则/融合/ORU |
| `heartbeat.py` | 最小硬件测试（摄像头 + UART 假三元组） |
| `data_collector.py` | 全链路主循环 `run(write_sd=...)`：调试打印 / 采集写 `/sdcard/` |

> 摄像头说明：H7 Plus 官方固件 v5.0.0 用 `csi` 模块驱动 OV5640（经典 `sensor` 模块可能不可用）。
> `camera.py` 运行时探测：有 `csi` 用 csi，否则回退 `sensor`。所有固件脚本统一走 `camera.init_camera()/snapshot()`。

---

## 2. 日常使用（占大头）：IDE 打开 main.py 直接 Run

**一次性部署**（只做一次）：

```bash
python tools/deploy_firmware.py --board D:\     # D:\ = OpenMV 插电脑后的 U 盘根（= /flash）
# 或打包后手动拖：python tools/deploy_firmware.py  ->  deploy/openmv_bundle/
#   （把包内 main.py + lib/ + models/ 全部拖进 U 盘根目录）
```

**日常循环**（秒级迭代，不烧录）：

1. OpenMV IDE 连接 **COM4**，打开 `firmware/main.py`
2. 改顶部配置：`RUN_MODE`（heartbeat/debug/collect）、`SCENARIO`、`MODE`、`RUN_ID`
3. 点 **Run**
   - `RUN_MODE=debug`：跑全链路，每 `PRINT_EVERY` 帧打印诊断（FPS/cx/NIS/门控/conf），**不写 SD**
   - `RUN_MODE=collect`：跑全链路，写 `/sdcard/experiments/<ts>/frame.bin`（**无 SD 时自动降级为 debug**）
   - `RUN_MODE=heartbeat`：最小硬件测试
4. 看输出 → 改配置/改算法 → 再 Run

---

## 3. 实验工作流（重点）

### 3.1 受控场景矩阵

`SCENARIO` × `MODE` 两维，全部在 `main.py` 顶部切换：

| SCENARIO | 内容 | 验证点 |
| --- | --- | --- |
| `smooth` | 平滑正弦轨迹 | 基线跟踪精度 |
| `occlusion` | 每 60 帧遮挡 10 帧 | R3 遮挡窗口 / R6 丢失确认 / ORU 重捕获 |
| `noise` | 高测量噪声 | 不确定性→自适应 R / 门控 / 置信度压制 |
| `switch` | 第 100 帧切换目标 | R2 目标切换仲裁 |
| `mixed` | 噪声 + 遮挡 + 运动 | 综合稳定性 |

`MODE=synthetic`：注入已知 GT（无需模型，现在就能跑）；`MODE=real`：真实检测（需 int8 模型 + 红球微调）。

### 3.2 消融（模块开关）

`data_collector.py` 的 `ExperimentConfig` 支持模块开关（`module_flags` 位掩码写入每条记录）：
`enable_kf` / `enable_symbolic` / `enable_gating` / `enable_gain` / `enable_oru`。
同一场景关掉某层再采集 = 消融数据。

### 3.3 数据回传与分析

```bash
# 板上采集结束 Ctrl-C 退出 -> USB 切 U 盘模式 -> 拖走 /sdcard/experiments/<ts>/frame.bin
# PC 端解析：
python tools/sd_parser.py frame.bin   # -> frame.csv / frame.jsonl + 摘要（含 NIS 门控一致性标定）
```

---

## 4. 分层烧录（烧录要分层，不要一次全上）

> 依据 `EdgeSentinel-current-phase-guide.md` Phase B：全链路分段上板，每段验证通过再叠下一层。

| 层 | 内容 | 验证标志 | 对应开关 |
| --- | --- | --- | --- |
| 0 | 心跳（摄像头 + UART） | FPS 打印、STM32 收到假三元组 | `RUN_MODE=heartbeat` |
| 1 | 采集链路基线（输出 + UART） | 三元组正确、frame.bin 可解析 | `ExperimentConfig` 全关其余 |
| 2 | + 自适应 KF + 增益调度 | KF 位置合理、无发散 | `enable_kf` `enable_gain` |
| 3 | + 符号层 + 融合判定 | 规则鲁棒性/置信度合理 | `enable_symbolic` |
| 4 | + 门控 R5 + ORU | 门控激活、遮挡重捕获正常 | `enable_gating` `enable_oru` |
| 5 | + FSM + APF（后续实机） | 状态机/避障行为 | decision 层 |

每层：改配置 → Run 验证 → 通过后开下一层开关。出问题时可精确定位到层。

---

## 5. 烧录（最后一步）

**前提**：分层烧录各层都验证通过，部署就位。

1. 在 `main.py` 顶部设好最终 `RUN_MODE`（通常 `collect`）与场景
2. OpenMV IDE 打开 `main.py` → **Tools → Save open script to OpenMV Cam**（存为 `/flash/main.py`，开机自启）
3. 上电自检：看 UART 输出确认按预期启动

**烧录后**：改逻辑需重烧；改场景/阈值/模式只改 SD 上 `board_config.py` 或重部署，不用重烧。

---

## 6. 注意事项

- UART 引脚 `board_config.UART_NUM`（默认 3 → **P4(TX)/P5(RX)**，官方文档确认）按实际接线改，别与 USB 调试口搞混
- microSD 挂载在 **`/sdcard`**（不是 `/sd`）；`data_collector` 采集输出到 `/sdcard/experiments/`，无 SD 自动降级 debug
- 摄像头：H7 Plus v5.0.0 用 `csi`（OV5640）；旧固件 `sensor` 回退，由 `camera.py` 自动处理
- `/flash` 是 24MB 可读写，模型放 `/flash/models/`，**无 SD 也能放模型**
- 打印节奏：OpenMV 的 print 走 USB VCP 很慢，`PRINT_EVERY` 别设 1（每帧打印会拖慢 FPS）
- 部署用 `--board` 时确保 OpenMV 处于 U 盘模式（未运行脚本时插入电脑）

---

## 附录：帧记录格式契约（177 字节小端，跨端唯一契约）

`<IBHBhBH` + `f`×40 + `BBBB`，字段顺序（51 项）：

| # | 字段 | 类型 | 说明 |
| --- | --- | --- | --- |
| 1 | timestamp_ms | u32 | 帧时间戳(ms) |
| 2 | scenario_id | u8 | 0=smooth 1=occlusion 2=noise 3=switch 4=mixed |
| 3 | run_id | u16 | 实验轮次 |
| 4 | module_flags | u8 | 位掩码 bit0=KF bit1=符号层 bit2=门控 bit3=增益 bit4=ORU |
| 5 | cx_offset | i16 | 输出：水平偏移[-160,160] |
| 6 | detected | u8 | 输出：检测标志 |
| 7 | area | u16 | 输出：面积 |
| 8 | gt_cx | f32 | Ground Truth cx |
| 9 | gt_cy | f32 | Ground Truth cy |
| 10 | gt_area | f32 | Ground Truth 面积 |
| 11 | detector_confidence | f32 | 检测器原始置信度 |
| 12 | sharpness | f32 | 峰值锐利度 |
| 13 | entropy | f32 | 局部熵 |
| 14 | kalman_cx | f32 | KF cx |
| 15 | kalman_cy | f32 | KF cy |
| 16 | kalman_vx | f32 | KF 速度 vx |
| 17 | kalman_vy | f32 | KF 速度 vy |
| 18 | nis | f32 | R5 马氏距离平方 |
| 19 | R_adapted | f32 | 自适应测量噪声 |
| 20 | ellipse_major | f32 | 置信椭圆半长轴 |
| 21 | ellipse_minor | f32 | 置信椭圆半短轴 |
| 22 | ellipse_angle | f32 | 置信椭圆旋转角(rad) |
| 23 | cv_area | f32 | CV 面积 |
| 24 | area_diff | f32 | CV 面积与 GT 面积差 |
| 25 | mask_ratio | f32 | HSV 掩码占比 |
| 26 | circularity | f32 | 圆形度 |
| 27 | u_t | f32 | 检测不确定性 |
| 28 | K_gain | f32 | 视觉伺服增益 |
| 29 | cx_filtered | f32 | 增益滤波后 cx 偏移 |
| 30 | color_match | f32 | 红球颜色匹配分 |
| 31 | shape_score | f32 | 红球形态分 |
| 32 | rho_R1 | f32 | R1 位置连续性鲁棒性 |
| 33 | rho_R3 | f32 | R3 遮挡窗口鲁棒性 |
| 34 | rho_R4 | f32 | R4 重现位置鲁棒性 |
| 35 | rho_R5 | f32 | R5' 门控裕度归一化 |
| 36 | rho_R6 | f32 | R6 持续丢失鲁棒性 |
| 37 | rho_R7 | f32 | R7 重捕获鲁棒性 |
| 38 | final_confidence | f32 | 融合后最终置信度 |
| 39 | verdict_code | u8 | 0=LOW 1=MODERATE 2=HIGH 3=HARD |
| 40 | fsm_state | u8 | 0=INIT 1=TRACKING 2=ATTENUATED 3=REACQ 4=LOST |
| 41 | switch_detected | u8 | R2 目标切换标志 |
| 42 | occl_state | u8 | 0=正常 1=遮挡中 2=本帧重捕获 |
| 43 | perception_ms | f32 | 感知耗时(ms) |
| 44 | cv_ms | f32 | CV 耗时(ms) |
| 45 | kalman_ms | f32 | KF 耗时(ms) |
| 46 | symbolic_ms | f32 | 符号层耗时(ms) |
| 47 | decision_ms | f32 | 决策耗时(ms) |
| 48 | pipeline_ms | f32 | 总耗时(ms) |
| 49 | ram_kb | f32 | 实时 RAM(KB, gc.mem_alloc) |
| 50 | temp_c | f32 | 温度(OpenMV 未暴露则 0) |
| 51 | fps | f32 | 瞬时 FPS |

**改格式必须同步两处**：`firmware/data_collector.py` 的 `RECORD_STRUCT`/`FIELDS` 与 `tools/sd_parser.py` 的 `RECORD_STRUCT`/`FIELDS`。

**完整性说明**：覆盖输出 + GT + 感知 + 跟踪(含协方差椭圆) + CV + 不确定性 + 伺服 + 红球候选 + 六条规则(R1-R7) + 融合 + 决策 + ORU 遮挡状态 + 分模块耗时 + RAM/FPS + 实验配置（场景/轮次/模块开关），满足论文受控实验的逐帧分析需求。
