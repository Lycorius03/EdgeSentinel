# 项目流程管控 -- EdgeSentinel

> 本文档管控整个项目的流程步骤、必须强制执行的行为规范、代码审查标准、版本管理策略。
> 所有开发人员（含 AI 辅助开发）必须遵守本文档中的规定。

**创建时间**：2026-07-21
**最后更新**：2026-07-21

---

## 目录

1. [实施阶段](#1-实施阶段)
2. [强制执行行为](#2-强制执行行为)
3. [代码规范](#3-代码规范)
4. [模块化原则](#4-模块化原则)
5. [测试策略](#5-测试策略)
6. [文档规范](#6-文档规范)
7. [变更管理](#7-变更管理)
8. [安全检查清单](#8-安全检查清单)
9. [里程碑验收标准](#9-里程碑验收标准)

---

## 1. 实施阶段

### Phase 0: 数据准备 [前置条件]

**必须完成**:

- [ ] 确认红球数据集实际形态（静态图 / 连续帧）
- [ ] 划分 KITTI 标定子集（含真值 track_id）
- [ ] 划分 KITTI 独立验证集（与标定子集物理隔离）

**验证方式**: 数据目录结构文档化，标定集/验证集互斥确认

---

### Phase 1: 感知前端跑通

**必须完成**:

- [ ] `perception/fomo_wrapper.py`: 加载 FOMO/ST-YOLOXn 开源预训练权重
- [ ] 冻结全部参数，确认 `requires_grad = False`
- [ ] 跑通前向推理，获取原始热力图和检测置信度

**禁止行为**:

- 不得对感知前端执行 `backward()`
- 不得修改预训练权重文件的任何参数

**验证方式**: 热力图可视化 + 单张图推理时间测量

---

### Phase 2: CV 补足 + 不确定性 + 自适应卡尔曼

**必须完成**:

- [ ] `cv_supplement/area_estimator.py`: 颜色分割 + 轮廓提取面积估计
- [ ] `perception/uncertainty.py`: 热力图熵 + 锐利度提取
- [ ] `tracking/adaptive_kalman.py`: 不确定性驱动的自适应测量噪声

**先决条件**: 不依赖标定数据，可用宽松占位阈值先跑通代码

**验证方式**: 合成测试用例 + 边界条件测试

---

### Phase 3: 符号化 + 规则引擎 + 融合判定

**必须完成**:

- [ ] `symbolic/discretize.py`: 五维符号化
- [ ] `symbolic/rules.py`: R1/R3/R4 鲁棒性计算公式
- [ ] `symbolic/fusion.py`: `compute_final_confidence`（含归一化修正）
- [ ] `symbolic/target_switch.py`: R2 独立仲裁分支

**先决条件**: 占位阈值即可，Phase 4 后再替换为标定值

**验证方式**: 单元测试覆盖所有规则分支

---

### Phase 4: 标定

**必须完成**:

- [ ] 跑 `calibration/calibrate_grammar_thresholds.py`
- [ ] 标定 `J_max`（p99.5）、面积变化率上限（p99.5）、`ε_reacq`（p95）
- [ ] 交叉验证 `W_max`（与 NSA-KF 3-5 帧经验值）
- [ ] 替换所有占位阈值为标定值

**禁止行为**:

- 不得使用标定子集做最终评估（数据泄漏）

**验证方式**: 标定报告 + 分布直方图

---

### Phase 5: 消融实验

**必须完成**:

- [ ] alpha 消融（网格 {0.3, 0.4, 0.5, 0.6, 0.7, 0.8}）
- [ ] W_obs 消融（网格 {1, 2, 3, 4, 5}）
- [ ] 画权衡曲线，取帕累托最优点
- [ ] (可选) k_R 敏感性消融

**禁止行为**:

- 若最优值落在网格边界，不得直接取边界值，需重新设计 alpha 范围

**验证方式**: 消融实验报告 + 权衡曲线图

---

### Phase 6: 红球蒸馏与微调

**必须完成**:

- [ ] 跑 `distillation/rtdetr_pseudo_label.py`
- [ ] 跑 `distillation/color_filter.py`
- [ ] 用加权伪标签轻量微调 FOMO/ST-YOLOXn
- [ ] 使用 AutoDL RTX 5090 执行微调

**禁止行为**:

- 伪标签精度不得作为论文创新点核心声明
- 若数据集为静态图，不得强行接入符号层时序加权

**验证方式**: 微调前后红球检测准确率对比

---

### Phase 7: 集成联调

**必须完成**:

- [ ] `decision/five_layer_filter.py`: 第一层替换为 `final_confidence`
- [ ] `decision/fsm.py`: 状态转移条件改用 `final_confidence`
- [ ] 实车联调，修正 `conf_threshold_low/mid`
- [ ] 补全 Lyapunov 稳定性推导

**验证方式**: 实车测试记录 + 稳定性分析文档

---

### Phase 8: 论文撰写

**必须完成**:

- [ ] 按论文大纲（第11节）撰写
- [ ] 诚实声明 Lyapunov 分析的完成状态
- [ ] 标注所有"待完成/待验证"项

---

## 2. 强制执行行为

### 2.1 每次代码变更必须执行

```text
1. 更新 docs/developer-log.md（日期 + 变更记录）
2. 如涉及参数变更，同步更新 configs/thresholds.yaml
3. 如涉及模块接口变更，同步更新本文档第4节（模块接口定义）
4. 运行相关单元测试
```

### 2.2 每次标定/实验必须执行

```text
1. 记录实验条件（硬件、数据集划分、参数值）
2. 保存原始实验日志
3. 更新 docs/developer-log.md
4. 若有结论性发现，记录到 docs/developer-log.md
```

### 2.3 禁止行为（零容忍）

| 禁止行为 | 原因 |
| --- | --- |
| 修改预训练权重 | 核心约束 |
| 对感知前端调用 backward() | 零训练成本要求 |
| 用标定集做最终评估 | 数据泄漏 |
| 修改 `uart/protocol.py` 中的输出接口定义 | 下游接口固定 |
| 在论文中声称 Lyapunov 分析已证明 | 理论工作未完成，必须诚实地说明状态 |
| 跳过单元测试直接提交 | 代码质量底线 |
| 在文档或代码中提及原项目名称 | 见用户要求 |
| 在项目文件中使用 emoji | 硬性禁止，零容忍 |
| 文件名使用中文 | 所有文件名必须为英文（代码 snake_case，文档 kebab-case） |
| 正式代码注释超过一行 | 注释必须精简至一行以内 |
| 同一文件中混用中英文注释 | 每个文件的注释语言必须保持一致 |
| 非项目 md 文件放在 docs/ 之外 | 除 README.md 外所有 md 文件必须放在 docs/ |
| README.md 出现多种语言混排 | README.md 仅能使用单一语言 |
| md 文件存在 lint 警告 | 所有 md 文件提交前必须零警告 |
| 关键文献未记录 | 所有引用文献必须记录在 docs/literature-review.md |
| 模块未实现数据采集接口 | 见 docs/data-collection-spec.md，零容忍 |
| 核心算法硬编码红球HSV阈值 | 符号层/卡尔曼/STL/融合模块必须与具体目标类别解耦，HSV阈值写入 configs/，切换目标只改配置文件 |
| 红球微调结果作为论文核心论据 | 红球微调仅作为工程拓展案例(Engineering Extension)，不得作为三条核心贡献的实验证据 |
| 红球数据参与核心参数标定或消融 | 标定脚本和消融实验全部基于KITTI真值，红球数据零参与，保证核心实验严谨性 |

### 2.4 必须使用开发者日志

每次有任何改动（代码、文档、配置、实验），**必须**在 `docs/developer-log.md` 中新增一条带时间戳的记录。格式：

```markdown
## YYYY-MM-DD HH:MM

### 变更类型: [代码/文档/配置/实验/其他]
### 变更模块: [模块名称]
### 变更摘要: [一句话描述]
### 详细说明: [变更的具体内容]
### 影响范围: [受影响的文件或模块]
### 验证状态: [已测试/待测试/不适用]
```

---

## 3. 代码规范

### 3.1 文件头注释

每个 Python 文件必须包含：

```python
"""
模块名: <module_name>
功能: <one-line description>
所属系统: EdgeSentinel
创建日期: YYYY-MM-DD
最后修改: YYYY-MM-DD
"""
```

### 3.2 类型标注

所有公共函数必须包含类型标注：

```python
def compute_final_confidence(
    detector_confidence: float,
    rho_R1: float,
    rho_R3: float,
    rho_R4: float,
    J_max: float,
    W_max: int,
    eps_reacq: float,
    alpha: float = 0.6
) -> tuple[float, str]:
    ...
```

### 3.3 命名规范

| 类型 | 规范 | 示例 |
| --- | --- | --- |
| 文件名 | `snake_case` | `area_estimator.py` |
| 类名 | `PascalCase` | `AdaptiveKalmanFilter` |
| 函数/方法 | `snake_case` | `compute_uncertainty()` |
| 常量 | `UPPER_SNAKE_CASE` | `CONF_THRESHOLD_LOW` |
| 私有成员 | `_leading_underscore` | `_validate_symbol()` |

### 3.4 配置与代码分离

所有可调参数必须在 `configs/thresholds.yaml` 中定义，不得在代码中硬编码魔法数字（单元测试中的测试用例常量除外）。

---

## 4. 模块化原则

### 4.1 模块拆分规则

- **单一职责**: 每个文件只做一件事
- **最大文件行数**: 单个文件不超过 500 行（超过即考虑拆分）
- **接口优先**: 每个模块对外暴露明确的输入/输出接口
- **零循环依赖**: 模块间依赖必须是有向无环图

### 4.2 模块接口定义

```text
perception/fomo_wrapper.py:
  IN: image (numpy array)
  OUT: heatmap, confidence_score

cv_supplement/area_estimator.py:
  IN: image, center_point
  OUT: area_pixels

perception/uncertainty.py:
  IN: heatmap
  OUT: u_t (float, [0,1])

tracking/adaptive_kalman.py:
  IN: measurement, u_t
  OUT: filtered_state

control/adaptive_gain.py:
  IN: u_t, area_t
  OUT: K_gain(t)

symbolic/discretize.py:
  IN: filtered_state, area, previous_state
  OUT: sigma_t (symbol tuple)

symbolic/rules.py:
  IN: sigma_sequence
  OUT: rho_R1, rho_R3, rho_R4

symbolic/fusion.py:
  IN: detector_confidence, rho_R1, rho_R3, rho_R4, params
  OUT: final_confidence, verdict

symbolic/target_switch.py:
  IN: sigma_sequence, observation_window
  OUT: switch_verdict

decision/fsm.py:
  IN: final_confidence, switch_verdict
  OUT: fsm_state

uart/protocol.py:
  IN: cx_offset, detected, area
  OUT: UART frame (INTERFACE FROZEN)
```

### 4.3 依赖关系图

```text
perception/ -----------+
                        +--> tracking/ --> control/ --+
cv_supplement/ ---------+                              |
                                                       +--> symbolic/ --> decision/ --> uart/
                                                       |
distillation/ (独立，仅 Phase 6 使用) -----------------+
calibration/ (独立，仅 Phase 4 使用)
experiments/ (独立，仅 Phase 5 使用)
configs/ (被所有模块依赖)
```

---

## 5. 测试策略

### 5.1 测试金字塔

```text
        +------+
        | E2E  |  <-- 少量全链路集成测试
       +--------+
       | 集成测试 |  <-- 模块间接口测试
      +----------+
      |  单元测试  |  <-- 每个模块核心逻辑的独立测试
      +----------+
```

### 5.2 最低测试要求

| 模块类型 | 最低覆盖率 | 必须覆盖 |
| --- | --- | --- |
| 核心算法 (`symbolic/`, `tracking/`, `control/`) | >= 90% 行覆盖率 | 所有分支条件、边界值 |
| CV 模块 (`cv_supplement/`) | >= 70% 行覆盖率 | 主要处理路径 |
| 工具/胶水代码 | >= 50% 行覆盖率 | 关键接口 |

### 5.3 必须测试的场景

- 正常输入（happy path）
- 边界输入（临界阈值 +/- epsilon）
- 异常输入（None、空数组、越界值）
- 数值稳定性（极值、NaN、Inf）

---

## 6. 文档规范

### 6.1 项目管理文档（`docs/` 目录）

| 文档 | 用途 | 更新时机 |
| --- | --- | --- |
| `developer-log.md` | 完整变更历史 | **每次改动** |
| `project-management.md` | 本文档 | 流程/规范变更时 |
| `tech-stack.md` | 技术依赖清单 | 依赖变更/新增时 |
| `literature-review.md` | 文献搜索与研究记录 | 阅读新文献时 |
| `data-collection-spec.md` | 强制数据采集规范 | 依赖变更/新增指标时 |

### 6.2 代码即文档

- 公共 API 必须包含 docstring
- 复杂算法必须包含公式注释或引用
- 非显而易见的决策必须有代码注释说明原因

---

## 7. 变更管理

### 7.1 开发者日志强制规则

**每次**有任何改动（包括但不限于代码修改、文档更新、配置调整、实验结果记录），**必须**在 `docs/developer-log.md` 中新增一条记录。

每条记录格式：

```markdown
## YYYY-MM-DD HH:MM

### 变更类型
### 变更模块
### 变更摘要
### 详细说明
### 影响范围
### 验证状态
```

### 7.2 回滚规则

若某次变更被后续变更覆盖或回滚：

- 在开发者日志中新增回滚记录
- 保留原始变更记录，标记为 `[已回滚]`
- 记录回滚原因

---

## 8. 安全检查清单

每次提交前必须确认：

- [ ] 无数据泄漏（标定集 != 评估集）
- [ ] 无 `backward()` 调用入侵感知前端
- [ ] `uart/protocol.py` 未被修改
- [ ] 论文创新点与非创新点有明确标注
- [ ] Lyapunov 部分未标记为"已证明"（如未完成）
- [ ] 开发者日志已更新
- [ ] 相关测试已通过

---

## 9. 里程碑验收标准

| Phase | 验收标准 | 输出物 |
| --- | --- | --- |
| Phase 0 | 数据划分文档完成 | 数据目录结构说明 |
| Phase 1 | 热力图可视化 + 推理时间记录 | `perception/` 模块 + 冒烟测试截图 |
| Phase 2 | 合成数据测试全部通过 | `cv_supplement/` + `tracking/` 模块 |
| Phase 3 | 规则引擎所有分支单元测试通过 | `symbolic/` 全套模块 |
| Phase 4 | 标定报告 + 阈值替换确认 | `calibration/` 报告 + 更新后的 `configs/` |
| Phase 5 | 消融报告含权衡曲线 + 最优值 | 消融实验原始数据 + 图表 |
| Phase 6 | 微调前后精度对比 | 蒸馏伪标签质量报告 |
| Phase 7 | 实车联调记录 + 稳定性文档 | 联调日志 + Lyapunov 分析 |
| Phase 8 | 稿件初稿 | 论文草稿 |

---

*本文档为项目流程的唯一权威来源，违反其中规定的行为应在代码审查中被指出并修正。*
