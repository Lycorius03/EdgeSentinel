# firmware/mini_pipeline.py -- 无 numpy 微型嵌入管线（常速 KF + STL 规则 + 融合 + 门控 + ORU）
# 供数据采集在 MCU 上运行，产出论文受控实验的真实跟踪/规则/融合数据。
# Phase B 可替换为完整移植；此处为可运行的紧凑实现（对角协方差近似，cx/cy 解耦）。
import math

# 门限 τ_g：理论 χ²₀.₉₅(2)=5.991，但真机手动移动红球实测 NIS p95≈15——恒速模型
# 跟不上机动使创新偏大。2026-08-22 用 1312 帧真机数据标定（udcat.calibration.calibrate_r
# 扫参，R_base=32 时 73% NIS 落在 [0.103,15]、p95=14.9），门限放宽到 15。
CHI2_95_2DOF = 15.0


class MiniKF:
    # 4 态常速 KF [cx,cy,vx,vy]，对角协方差近似，无 numpy；含自适应 R、NIS、
    # 遮挡期外推发散控制（V2 A4：速度阻尼 + Q 通胀 + P 上限）
    # R_base/q_acc 经真机标定（2026-08-22）：8→32、0.5→1.0 吸收机动造成的模型误差。
    def __init__(self, r_base=32.0, k_r=2.0, q_acc=1.0,
                 occl_damp_factor=0.9, occl_q_inflate=1.5, occl_p_cap=400.0):
        self.r_base = r_base
        self.k_r = k_r
        self.q_acc = q_acc
        self.occl_damp_factor = occl_damp_factor
        self.occl_q_inflate = occl_q_inflate
        self.occl_p_cap = occl_p_cap
        self._last_z = None
        self.reset(160.0, 120.0)

    def reset(self, cx, cy):
        self.x = [float(cx), float(cy), 0.0, 0.0]
        self.P = [100.0, 100.0, 10.0, 10.0]   # diag: cx,cy,vx,vy 方差
        self.r_adapted = self.r_base
        self._last_z = None

    def update(self, zx, zy, u_t, dt=1.0):
        # 自适应 R_t = R_base * (1 + k_R * u_t)
        r = self.r_base * (1.0 + self.k_r * u_t)
        self.r_adapted = r
        dt2 = dt * dt
        # 速度：观测间位置差分 EMA（比 KF 增益学习更快收敛，抗机动/移动丢）
        if self._last_z is not None:
            dvx = (zx - self._last_z[0]) / max(dt, 1e-3)
            dvy = (zy - self._last_z[1]) / max(dt, 1e-3)
            self.x[2] = 0.7 * self.x[2] + 0.3 * dvx
            self.x[3] = 0.7 * self.x[3] + 0.3 * dvy
        self._last_z = (zx, zy)
        # 预测
        self.x[0] += self.x[2] * dt
        self.x[1] += self.x[3] * dt
        self.P[0] += self.P[2] * dt2 + self.q_acc * dt2
        self.P[1] += self.P[3] * dt2 + self.q_acc * dt2
        self.P[2] += self.q_acc * dt2
        self.P[3] += self.q_acc * dt2
        # 更新（逐轴标量 KF，速度由差分 EMA 维护，位置 KF 保留）
        kx = self.P[0] / (self.P[0] + r)
        ky = self.P[1] / (self.P[1] + r)
        innov_x = zx - self.x[0]
        innov_y = zy - self.x[1]
        self.x[0] += kx * innov_x
        self.x[1] += ky * innov_y
        self.P[0] *= (1.0 - kx)
        self.P[1] *= (1.0 - ky)
        self.P[2] *= (1.0 - kx)
        self.P[3] *= (1.0 - ky)
        # NIS = innov^T S^-1 innov, S = P_pos + R（对角）
        sx = self.P[0] + r
        sy = self.P[1] + r
        nis = innov_x * innov_x / sx + innov_y * innov_y / sy
        return {"cx": self.x[0], "cy": self.x[1], "vx": self.x[2], "vy": self.x[3],
                "nis": nis, "R": r,
                "ellipse_major": math.sqrt(self.P[0]) * 2.4477,
                "ellipse_minor": math.sqrt(self.P[1]) * 2.4477,
                "ellipse_angle": 0.0}

    def recapture_correction(self, zx, zy, dt_s):
        # ORU 轻量版: 用虚拟轨迹反算隐含速度并重置状态
        vx = (zx - self.x[0]) / max(dt_s, 1.0)
        vy = (zy - self.x[1]) / max(dt_s, 1.0)
        self.x = [float(zx), float(zy), vx, vy]
        self.P = [25.0, 25.0, 5.0, 5.0]

    def predict_occluded(self, occluded_frames=1, dt=1.0):
        # V2 A4: 遮挡期外推（无 numpy，与 PC 端 predict_occluded 语义一致）。
        # 速度按 damp^frames 衰减（目标可能减速/转向），过程噪声放大 q_inflate，
        # 位置方差封顶 p_cap 防 R7 门控椭圆无限膨胀。返回与 update() 同构的 dict，
        # nis 置为超门限值（不可门控）。
        damp = self.occl_damp_factor ** float(occluded_frames)
        self.x[2] *= damp
        self.x[3] *= damp
        dt2 = dt * dt
        q = self.q_acc * self.occl_q_inflate
        self.x[0] += self.x[2] * dt
        self.x[1] += self.x[3] * dt
        self.P[0] += self.P[2] * dt2 + q * dt2
        self.P[1] += self.P[3] * dt2 + q * dt2
        self.P[2] += q * dt2
        self.P[3] += q * dt2
        if self.P[0] > self.occl_p_cap:
            self.P[0] = self.occl_p_cap
        if self.P[1] > self.occl_p_cap:
            self.P[1] = self.occl_p_cap
        return {"cx": self.x[0], "cy": self.x[1], "vx": self.x[2], "vy": self.x[3],
                "nis": CHI2_95_2DOF + 1.0, "R": self.r_adapted,
                "ellipse_major": math.sqrt(self.P[0]) * 2.4477,
                "ellipse_minor": math.sqrt(self.P[1]) * 2.4477,
                "ellipse_angle": 0.0}


class MiniKF_CA:
    # 二阶（恒定加速度）KF，6 态 [cx,vx,ax, cy,vy,ay]，每轴 3x3 协方差，无 numpy。
    # 真机滚动球数据对比（2026-08-22 修复 F·P·F^T 与协方差解包后重测，1312 帧，
    # 排除前 5 帧启动瞬态）：gate 通过率 CA 0.767 vs CV 0.757；中位 |估计−测量|
    # CA 2.02 vs CV 8.65 px；p95 CA 48.8 vs CV 81.9 px——CA 全面不劣、主要指标更优。
    # 早前记录的「CA 0.60 < CV 0.726」为修复前旧数据，已更正。R/q 标定同 MiniKF。
    F = ((1.0, 1.0, 0.5), (0.0, 1.0, 1.0), (0.0, 0.0, 1.0))

    def __init__(self, r_base=32.0, k_r=2.0, q_acc=1.0,
                 occl_damp_factor=0.9, occl_q_inflate=1.5, occl_p_cap=400.0):
        self.r_base = r_base
        self.k_r = k_r
        self.q_acc = q_acc
        self.occl_damp_factor = occl_damp_factor
        self.occl_q_inflate = occl_q_inflate
        self.occl_p_cap = occl_p_cap
        self.r_adapted = r_base
        self._last_z = None
        self.reset(160.0, 120.0)

    def reset(self, cx, cy):
        # 每轴状态 [pos, vel, acc]，P 为 3x3 对称（存上三角展开 6 元）
        self.sx = [cx, 0.0, 0.0]
        self.sy = [cy, 0.0, 0.0]
        self.Px = [100.0, 0.0, 0.0, 10.0, 0.0, 5.0]   # [P00,P01,P02,P11,P12,P22]
        self.Py = list(self.Px)
        self._last_z = None

    def _predict(self, s, P, q):
        # x = F x; P = F P F^T + Q（CA 白噪声加速度离散 Q）。P 存对称上三角
        # [p00,p01,p02,p11,p12,p22]。展开：F·P 行 = [p00+p01+.5p02, p01+p11+.5p12, p02+p12+.5p22],
        # [p01+p02, p11+p12, p12+p22], [p02, p12, p22]；再右乘 F^T 得下三角元素。
        x0 = s[0] + s[1] + 0.5 * s[2]
        x1 = s[1] + s[2]
        x2 = s[2]
        p00, p01, p02, p11, p12, p22 = P
        fp00 = p00 + p01 + 0.5 * p02
        fp01 = p01 + p11 + 0.5 * p12
        fp02 = p02 + p12 + 0.5 * p22
        fp11 = p11 + p12
        fp12 = p12 + p22
        n00 = fp00 + fp01 + 0.5 * fp02 + 0.25 * q
        n01 = fp01 + fp02 + 0.5 * q
        n02 = fp02 + 0.5 * q
        n11 = fp11 + fp12 + q
        n12 = fp12 + q
        n22 = p22 + q
        return [x0, x1, x2], [n00, n01, n02, n11, n12, n22]

    def _update(self, s, P, z, r):
        # K = P H^T / (H P H^T + R)，H=[1,0,0]
        p00, p01, p02, p11, p12, p22 = P
        S = p00 + r
        k0, k1, k2 = p00 / S, p01 / S, p02 / S
        inn = z - s[0]
        s = [s[0] + k0 * inn, s[1] + k1 * inn, s[2] + k2 * inn]
        # P = (I - K H) P
        return s, [p00 * (1.0 - k0), p01 * (1.0 - k0), p02 * (1.0 - k0),
                   p11 - k1 * p01, p12 - k1 * p02, p22 - k2 * p02], inn

    def update(self, zx, zy, u_t, dt=1.0):
        r = self.r_base * (1.0 + self.k_r * u_t)
        self.r_adapted = r
        if self._last_z is not None:
            # 速度/加速度用观测差分 EMA（比纯 KF 收敛快），与 MiniKF 一致
            vx = (zx - self._last_z[0]) / max(dt, 1e-3)
            vy = (zy - self._last_z[1]) / max(dt, 1e-3)
            self.sx[1] = 0.7 * self.sx[1] + 0.3 * vx
            self.sy[1] = 0.7 * self.sy[1] + 0.3 * vy
        self._last_z = (zx, zy)
        self.sx, self.Px = self._predict(self.sx, self.Px, self.q_acc)
        self.sy, self.Py = self._predict(self.sy, self.Py, self.q_acc)
        self.sx, self.Px, inx = self._update(self.sx, self.Px, zx, r)
        self.sy, self.Py, iny = self._update(self.sy, self.Py, zy, r)
        nis = inx * inx / (self.Px[0] + r) + iny * iny / (self.Py[0] + r)
        return {"cx": self.sx[0], "cy": self.sy[0], "vx": self.sx[1], "vy": self.sy[1],
                "nis": nis, "R": r,
                "ellipse_major": math.sqrt(self.Px[0]) * 2.4477,
                "ellipse_minor": math.sqrt(self.Py[0]) * 2.4477,
                "ellipse_angle": 0.0}

    def predict_occluded(self, occluded_frames=1, dt=1.0):
        damp = self.occl_damp_factor ** float(occluded_frames)
        self.sx[1] *= damp
        self.sy[1] *= damp
        self.sx[2] *= damp * 0.8
        self.sy[2] *= damp * 0.8
        q = self.q_acc * self.occl_q_inflate
        self.sx, self.Px = self._predict(self.sx, self.Px, q)
        self.sy, self.Py = self._predict(self.sy, self.Py, q)
        self.Px = [min(v, self.occl_p_cap) for v in self.Px]
        self.Py = [min(v, self.occl_p_cap) for v in self.Py]
        return {"cx": self.sx[0], "cy": self.sy[0], "vx": self.sx[1], "vy": self.sy[1],
                "nis": CHI2_95_2DOF + 1.0, "R": self.r_adapted,
                "ellipse_major": math.sqrt(self.Px[0]) * 2.4477,
                "ellipse_minor": math.sqrt(self.Py[0]) * 2.4477,
                "ellipse_angle": 0.0}

    def recapture_correction(self, zx, zy, dt_s):
        vx = (zx - self.sx[0]) / max(dt_s, 1.0)
        vy = (zy - self.sy[0]) / max(dt_s, 1.0)
        self.sx = [float(zx), vx, 0.0]
        self.sy = [float(zy), vy, 0.0]
        self.Px = [25.0, 0.0, 0.0, 5.0, 0.0, 2.0]
        self.Py = list(self.Px)


class MiniRules:
    # R1/R3/R4/R5/R6/R7 鲁棒性计算（与 PC 端 symbolic.rules 对齐的紧凑版）
    def __init__(self, j_max=60.0, w_max=20, eps_reacq=150.0, r6_n=3,
                 eps_size=50.0, eps_color=0.2):
        self.j_max = j_max
        self.w_max = w_max
        self.eps_reacq = eps_reacq
        self.r6_n = r6_n
        self.eps_size = eps_size
        self.eps_color = eps_color

    def evaluate(self, abs_delta_cx, frames_lost, nis, size, size_pred,
                 reacq_frames, position_error=0.0,
                 color_score=None, ref_color=None):
        rho_R1 = self.j_max - abs_delta_cx
        rho_R3 = self.w_max - frames_lost
        rho_R4 = self.eps_reacq - position_error
        # R5': tanh((tau - nis) / tau)
        rho_R5 = math.tanh((CHI2_95_2DOF - nis) / CHI2_95_2DOF)
        rho_R6 = float(self.r6_n - frames_lost)
        rho_R7 = float(self.w_max - reacq_frames)
        # IsOriginalTrack: 门控 + 尺寸一致性 + 颜色一致性（V2 A3，颜色缺席视为通过）
        size_ok = abs(size - size_pred) <= self.eps_size
        gated = nis <= CHI2_95_2DOF
        color_ok = True
        if color_score is not None and ref_color is not None:
            color_ok = abs(color_score - ref_color) <= self.eps_color
        return {"rho_R1": rho_R1, "rho_R3": rho_R3, "rho_R4": rho_R4,
                "rho_R5": rho_R5, "rho_R6": rho_R6, "rho_R7": rho_R7,
                "gated": gated, "is_original": bool(gated and size_ok and color_ok)}


def fuse(detector_conf, rho_R1, rho_R3, rho_R4, rho_R5, alpha=0.7, beta=0.5,
         color_match=None, shape_score=None, w_max=20.0, eps_reacq=150.0):
    # 融合: 硬否决(R1/R4) + 平滑融合(R3/R4/R5') + 外观分数(beta)。
    # w_max/eps_reacq 供 R3/R4 归一化（与 PC 端 fusion.FusionJudge 对齐，不再硬编码 5/20）。
    if rho_R1 < 0.0:
        return 0.0, 3   # HARD (R1 瞬移)
    if rho_R4 < -eps_reacq:
        return 0.0, 3   # HARD (R4 重现严重偏离)
    n_R3 = max(-1.0, min(1.0, rho_R3 / w_max))
    n_R4 = max(-1.0, min(1.0, rho_R4 / eps_reacq))
    sym = max(0.0, min(n_R3, n_R4, rho_R5))
    unit = (sym + 1.0) / 2.0
    conf = alpha * detector_conf + (1.0 - alpha) * unit
    if color_match is not None and shape_score is not None:
        app = (color_match + shape_score) / 2.0
        conf = beta * conf + (1.0 - beta) * app
    if conf < 0.3:
        return conf, 0   # LOW
    if conf < 0.6:
        return conf, 1   # MODERATE
    return conf, 2       # HIGH
