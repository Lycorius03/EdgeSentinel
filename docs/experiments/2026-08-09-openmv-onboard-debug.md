# OpenMV 真机临时调试实验日志（红球数据集到位前）

> 日期：2026-08-09
> 目标：验证 firmware 全链路在真实 OpenMV 硬件上的运行，为红球数据集/真实检测到位前的受控实验铺路。
> 方式：**纯 RAM 临时运行（不烧录）**，通过 USB VCP REPL 逐模块 exec 推送。

## 1. 硬件与连接

| 项目 | 值 |
|---|---|
| 设备 | OpenMV Cam H7 Plus（OPENMV4P-STM32H743）|
| 固件 | OpenMV v4.5.0 / MicroPython v1.20-omv-r8 |
| USB | VID_1209&PID_ABD1 → COM4（VCP）+ U 盘（/flash）|
| VSCode 插件 | singtown.openmv 2.5.1（含 MCP server）|
| 板端 flash | 33.5MB 可用；`/flash/main.py` 已烧录（此前部署），`/flash/lib` **无模块** |
| microSD | **未挂载**（collect 模式自动降级 debug）|
| 摄像头 | `sensor` 模块（QVGA 320×240 RGB565）；固件 4.5.0 **无 csi** |

**连接通道**：VSCode OpenMV 插件自带的 MCP server（127.0.0.1:15257）要求固件 ≥4.5.6，
本机 4.5.0 被拒。改用 **pyserial 直连 COM4 的 MicroPython raw REPL**（与 OpenMV IDE 同机制）。
工具：[tools/openmv_repl.py](../../tools/openmv_repl.py)、[tools/build_bundle.py](../../tools/build_bundle.py)。

## 2. 验证结果（分层）

| 层 | 内容 | 结果 |
|---|---|---|
| 0 | heartbeat（摄像头 + UART）| ✅ FPS 46.6，假三元组持续发送 |
| 1-4 | debug 全链路（smooth/occlusion/noise/switch/mixed）| ✅ 全部跑通，FPS 46.6 恒定 |

**5 个场景表现**：

| 场景 | 关键观察 |
|---|---|
| smooth | cx 正弦轨迹 [-70,70] 平滑，NIS 首帧 12.85 后收敛到 <3，门控全开，conf 0.85-0.87 |
| occlusion | 遮挡窗口（每 60 帧遮 10）门控关闭（NIS 超限），恢复后重捕获 g=1 |
| noise | NIS 波动 6~45，门控频繁正确关闭 |
| switch | 100 帧切换后 cx 从 +90→-91 平滑过渡，NIS 全程 <4 |
| mixed | 遮挡 + 噪声 + 运动，NIS 偶尔发散（最高 72-413），门控响应正确 |

## 3. 发现的问题与观察

### 3.1 已修复

- **`scenarios.py` 用 `random.Random()`**：MicroPython 的 `random` 无 `Random` 类，真机跑
  pipeline 时抛 `AttributeError`。已改为 `random.seed()` + 模块级 `randint/uniform`（PC/MCU 双侧确定性一致）。

### 3.2 待红球真实检测调优（记录，不阻塞）

- **无检测帧融合置信度偏高**：遮挡/噪声下 `det=0` 时 `conf` 仍达 0.50-0.81。根因：synthetic
  模式 `color_match=0.9, shape_score=0.8` 恒定注入 `fuse()` 的 appearance 分支
  （`conf = 0.7*unit + 0.3*app`）。真实检测时应让外观分随 `det` 门控，遮挡期压置信度。
- **遮挡期 KF 外推漂移**：mixed 场景遮挡窗口内 cx 漂移明显（NIS 72+），速度阻尼/方差封顶
  已生效但极端工况仍发散。属预期（受控实验中度量），真实数据到位后再调 `occl_damp/q_inflate`。

### 3.3 环境注意

- 固件 4.5.0（旧于 VSCode 插件 MCP 要求 4.5.6）。当前 REPL 通道不受影响；后续若要用
  MCP 工具的帧预览/烧录，需**升级固件**（涉及烧录，另行确认）。
- `/flash` 无 `lib/` 模块目录、无 SD 卡。临时运行全靠 REPL 逐模块 exec。

## 4. 实验原始输出

调试原始日志（`data/exp_logs/debug_*.log`）已随数据清理移除，正式采集数据见 §5.3。

## 5. 数据收集（管道已验证，样本已存本地 PC）

### 5.1 重要发现：OpenMV 4.5.0 的 U 盘拖文件不可行

- REPL/VCP 模式下 `/flash` 在 VFS 层不可见（`listdir('/flash')` 报 ENOENT），
  **根目录 `/` 才是 flash**（`.openmv_disk/main.py/...`）。
- 即使写到 `/experiments/`（根下可写），**U 盘（MSC）模式显示的是独立快照**，
  REPL 写入的文件无法通过 U 盘读到（对照实验：`/sync_test.txt` 设备端存在、U 盘端不可见）。
  DTR/RTS 软复位不解决。

### 5.2 改用 USB VCP 直传 PC（方案）

- 板端攒批（每 50 帧）把 177 字节帧记录 hex 经 print 输出；
  PC 端 [tools/openmv_capture.py](../../tools/openmv_capture.py) 接收解码写本地 `frame.bin`。
- 完全不动设备 flash、不依赖 SD/U 盘，数据直接进本地 PC 文件夹。
- FPS 影响：写文件路径 ~38，hex 传输路径略降（可接受）。

### 5.3 已收集样本（`data/collected/2026-08-09/`）

| 样本 | 场景 | 帧数 | 检测率 | GT误差(px) | 均值NIS | 说明 |
|---|---|---|---|---|---|---|
| smooth_run1 | smooth | 458 | 98.9% | 0.93 | 1.18 | 基线最优 |
| occlusion_run1 | occlusion | 318 | 70.8% | 4.18 | 5.35 | 遮挡窗口 |
| noise_run1 | noise | 319 | 26.6% | 6.55 | 20.63 | 门控大幅关闭 |
| switch_run1 | switch | 318 | 97.5% | 1.96 | 5.24 | 目标切换 |
| mixed_run1 | mixed | 317 | 69.4% | 5.64 | 11.16 | 综合 |
| smooth_run2_ablate_none | smooth(全关) | 225 | 100% | 1.44 | 6.99 | 消融对照 |

每个 `.bin` 有对应 `.csv` / `.jsonl`（sd_parser 生成）。SD 卡到位后可重收批量或从本地导入。

### 5.4 待调优项（红球真实检测前）

- **noise 场景 detected 仅 26.6%**：高噪声下门控（NIS≤5.991）关闭了约 3/4 帧，自适应 R
  （`k_R`）或门控阈值偏严，需评估是否过度抑制。
- **遮挡/混合场景 conf 偏高**（无检测时 0.79-0.83）：fuse 的 appearance 分（synthetic 恒
  0.85）在 det=0 时仍拉高置信度，真实检测时应随 det 门控。
- sd_parser 报 `TAU_NEEDS_RECAL`（p95≈2.0 < 理论 5.99）：`R/k_R` 标定偏保守，可后续调整。

## 6. 下一步（数据收集）

- 红球数据集/SD 卡到位后：批量收集 5 场景 × 消融配置到 `/sdcard/experiments/`，
  或继续用 [tools/openmv_capture.py](../../tools/openmv_capture.py) 直传本地。
