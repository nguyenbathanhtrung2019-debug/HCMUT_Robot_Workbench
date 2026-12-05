#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kin.py — Động học thuận & nghịch cánh tay 6 bậc tự do Yaskawa MotoMINI (khớp S, L, U, R, B, T).
Thông số chuẩn tài liệu Thí nghiệm Robot ĐHBK & YRC1000micro:
  - D1 = 103 mm, A1 = 20 mm, A2 = 165 mm, D4 = 165 mm, D6 = 40 mm (tầm với 350 mm).
  - Tỷ lệ xung/độ (Pulse/deg): S=34816/30, L=102400/90, U=51200/90, R/B/T=10204/30.
"""

import math
import numpy as np
from .mathx import (
    dh_standard,
    rotz,
    tf,
    rpy_deg_to_rotation,
    rotation_to_rpy_deg,
    rotation_error_vec,
)

D1 = 103.0
A1 = 20.0
A2 = 165.0
D4 = 165.0
D6 = 40.0


class MotoMini6DOF:
    """Mô hình động học 6 bậc tự do chuẩn Yaskawa MotoMINI."""

    JOINT_NAMES = ("S", "L", "U", "R", "B", "T")

    PULSE_PER_DEG = np.array([
        34816.0 / 30.0,    # S (J1)
        102400.0 / 90.0,   # L (J2)
        51200.0 / 90.0,    # U (J3)
        10204.0 / 30.0,    # R (J4)
        10204.0 / 30.0,    # B (J5)
        10204.0 / 30.0,    # T (J6)
    ], dtype=float)

    JOINT_LIMITS_DEG = np.array([
        [-170.0, 170.0],   # S
        [ -90.0,  85.0],   # L
        [ -95.0,  60.0],   # U
        [-140.0, 140.0],   # R
        [-210.0, 210.0],   # B
        [-360.0, 360.0],   # T
    ], dtype=float)

    def __init__(self, base_xyz=(0.0, 0.0, 0.0), base_yaw_deg=0.0, tool_length=50.0, name="R1"):
        self.name = name
        self.d1 = D1
        self.a1 = A1
        self.a2 = A2
        self.d4 = D4
        self.d6 = D6
        self.tool_length = float(tool_length)

        self.T_world_base = tf(rotz(math.radians(base_yaw_deg)), base_xyz)
        self.T_base_world = tf(
            self.T_world_base[:3, :3].T,
            -(self.T_world_base[:3, :3].T @ self.T_world_base[:3, 3])
        )
        self.T_user = tf(rotz(math.radians(25.0)), (150.0, -100.0, 0.0))

    def clamp_joints(self, q_deg) -> np.ndarray:
        q = np.asarray(q_deg, dtype=float)
        return np.clip(q, self.JOINT_LIMITS_DEG[:, 0], self.JOINT_LIMITS_DEG[:, 1])

    def within_joint_limits(self, q_deg, margin_deg: float = 0.0) -> bool:
        q = np.asarray(q_deg, dtype=float)
        lo = self.JOINT_LIMITS_DEG[:, 0] + margin_deg
        hi = self.JOINT_LIMITS_DEG[:, 1] - margin_deg
        return bool(np.all(q >= lo) and np.all(q <= hi))

    def joints_to_pulses(self, q_deg) -> np.ndarray:
        return np.round(np.asarray(q_deg, dtype=float) * self.PULSE_PER_DEG).astype(int)

    def pulses_to_joints(self, pulses) -> np.ndarray:
        return np.asarray(pulses, dtype=float) / self.PULSE_PER_DEG

    def forward_kinematics(self, q_deg, in_world=True):
        """Trả về danh sách 8 ma trận 4x4: [T0, T1, T2, T3, T4, T5, T6, T_tcp]."""
        q = np.radians(np.asarray(q_deg, dtype=float))
        s_j, l_j, u_j, r_j, b_j, t_j = q

        A_1 = dh_standard(self.a1,  math.pi * 0.5, self.d1,  s_j)
        A_2 = dh_standard(self.a2,  0.0,           0.0,      l_j + math.pi * 0.5)
        A_3 = dh_standard(0.0,      math.pi * 0.5, 0.0,      u_j)
        A_4 = dh_standard(0.0,     -math.pi * 0.5, self.d4, -r_j)
        A_5 = dh_standard(0.0,      math.pi * 0.5, 0.0,      math.pi * 0.5 - b_j)
        A_6 = dh_standard(0.0,      0.0,           self.d6,  math.pi - t_j)
        A_tool = tf(None, (0.0, 0.0, self.tool_length))

        T0 = self.T_world_base.copy() if in_world else np.eye(4, dtype=float)
        T1 = T0 @ A_1
        T2 = T1 @ A_2
        T3 = T2 @ A_3
        T4 = T3 @ A_4
        T5 = T4 @ A_5
        T6 = T5 @ A_6
        T_tcp = T6 @ A_tool
        return [T0, T1, T2, T3, T4, T5, T6, T_tcp]

    def get_tcp_pose_base(self, q_deg) -> np.ndarray:
        T_tcp = self.forward_kinematics(q_deg, in_world=False)[-1]
        return np.concatenate([T_tcp[:3, 3], rotation_to_rpy_deg(T_tcp[:3, :3])])

    def get_tcp_pose_world(self, q_deg) -> np.ndarray:
        T_tcp = self.forward_kinematics(q_deg, in_world=True)[-1]
        return np.concatenate([T_tcp[:3, 3], rotation_to_rpy_deg(T_tcp[:3, :3])])

    def jacobian_base(self, q_deg) -> np.ndarray:
        frames = self.forward_kinematics(q_deg, in_world=False)
        p_tcp = frames[-1][:3, 3]
        axis_signs = (1.0, 1.0, 1.0, -1.0, -1.0, -1.0)
        J = np.zeros((6, 6), dtype=float)
        for i in range(6):
            z_i = frames[i][:3, 2] * axis_signs[i]
            p_i = frames[i][:3, 3]
            J[:3, i] = np.cross(z_i, p_tcp - p_i)
            J[3:, i] = z_i
        return J

    def _analytical_ik_seed_base(self, p_base: np.ndarray, R_base: np.ndarray, q_ref_deg: np.ndarray):
        d_total = self.d6 + self.tool_length
        p_w = p_base - d_total * R_base[:, 2]

        q1 = math.atan2(float(p_w[1]), float(p_w[0]))
        r_horiz = math.hypot(float(p_w[0]), float(p_w[1])) - self.a1
        z_rel = float(p_w[2]) - self.d1

        dist_sq = r_horiz * r_horiz + z_rel * z_rel
        max_reach = self.a2 + self.d4 - 1e-4
        if dist_sq > max_reach * max_reach:
            scale = max_reach / math.sqrt(dist_sq)
            r_horiz *= scale
            z_rel *= scale
            dist_sq = max_reach * max_reach

        cos_a = (dist_sq - self.a2 * self.a2 - self.d4 * self.d4) / (2.0 * self.a2 * self.d4)
        cos_a = max(-1.0, min(1.0, cos_a))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
        q3 = math.atan2(cos_a, sin_a)

        phi = math.atan2(z_rel, r_horiz)
        psi = math.atan2(self.d4 * math.cos(q3), self.a2 + self.d4 * math.sin(q3))
        theta2 = phi + psi
        q2 = theta2 - math.pi * 0.5

        A_1 = dh_standard(self.a1, math.pi * 0.5, self.d1, q1)
        A_2 = dh_standard(self.a2, 0.0, 0.0, q2 + math.pi * 0.5)
        A_3 = dh_standard(0.0, math.pi * 0.5, 0.0, q3)
        R03 = (A_1 @ A_2 @ A_3)[:3, :3]
        M = R03.T @ R_base

        sin_th5 = math.hypot(float(M[0, 2]), float(M[1, 2]))
        cos_th5 = float(M[2, 2])

        candidates = []
        for sign in (+1.0, -1.0):
            th5 = math.atan2(sign * sin_th5, cos_th5)
            q5 = math.pi * 0.5 - th5
            if abs(sin_th5) > 1e-5:
                th4 = math.atan2(float(M[1, 2]) * sign, float(M[0, 2]) * sign)
                q4 = -th4
            else:
                q4 = math.radians(float(q_ref_deg[3]))
            A_4 = dh_standard(0.0, -math.pi * 0.5, self.d4, -q4)
            A_5 = dh_standard(0.0, math.pi * 0.5, 0.0, math.pi * 0.5 - q5)
            R56 = (R03 @ (A_4 @ A_5)[:3, :3]).T @ R_base
            th6 = math.atan2(float(R56[1, 0]), float(R56[0, 0]))
            q6 = math.pi - th6

            cand = np.degrees([q1, q2, q3, q4, q5, q6])
            cand[4] -= 360.0 * round(cand[4] / 360.0)
            for j in (3, 5):
                diff = cand[j] - q_ref_deg[j]
                cand[j] -= 360.0 * round(diff / 360.0)
            cand = self.clamp_joints(cand)
            T_chk = self.forward_kinematics(cand, in_world=False)[-1]
            ep = float(np.linalg.norm(T_chk[:3, 3] - p_base))
            er = float(np.linalg.norm(rotation_error_vec(T_chk[:3, :3], R_base)))
            fk_pen = 1e6 * (ep * ep + (er * 120.0) ** 2)
            cost = fk_pen + float(np.sum(((cand - q_ref_deg) * np.array([1.2, 1.2, 1.2, 0.7, 1.0, 0.4])) ** 2))
            candidates.append((cost, cand))

        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def inverse_kinematics(self, target_xyz, target_R, q_init_deg=None, in_world=True) -> np.ndarray:
        if q_init_deg is None:
            q_ref = np.zeros(6, dtype=float)
        else:
            q_ref = np.asarray(q_init_deg, dtype=float).copy()

        p_t = np.asarray(target_xyz, dtype=float)
        R_t = np.asarray(target_R, dtype=float)
        if in_world:
            T_w = tf(R_t, p_t)
            T_b = self.T_base_world @ T_w
            p_base = T_b[:3, 3]
            R_base = T_b[:3, :3]
        else:
            p_base = p_t
            R_base = R_t

        q = self._analytical_ik_seed_base(p_base, R_base, q_ref)
        lam = 14.0
        for _ in range(18):
            T_cur = self.forward_kinematics(q, in_world=False)[-1]
            e_p = p_base - T_cur[:3, 3]
            e_r = rotation_error_vec(T_cur[:3, :3], R_base)
            if float(np.linalg.norm(e_p)) < 0.02 and float(np.linalg.norm(e_r)) < 4e-4:
                break
            err6 = np.concatenate([e_p, e_r * 95.0])
            J = self.jacobian_base(q).copy()
            J[3:, :] *= 95.0
            dq_rad = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), err6)
            dq_deg = np.clip(np.degrees(dq_rad), -18.0, 18.0)
            q = self.clamp_joints(q + dq_deg)

        for j in (3, 5):
            diff = q[j] - q_ref[j]
            if abs(diff) > 185.0:
                q_alt = q[j] - 360.0 * round(diff / 360.0)
                if self.JOINT_LIMITS_DEG[j, 0] <= q_alt <= self.JOINT_LIMITS_DEG[j, 1]:
                    q[j] = q_alt
        return self.clamp_joints(q)

    def jog_step(self, q_deg, coord_mode: str, axis_idx: int, direction: float,
                 speed_level: str = "MED", high_speed: bool = False) -> np.ndarray:
        q = np.asarray(q_deg, dtype=float).copy()
        joint_steps = {"INCH": 0.25, "SLOW": 1.0, "MED": 2.8, "FAST": 6.0}
        lin_steps = {"INCH": 0.5, "SLOW": 2.0, "MED": 5.5, "FAST": 12.0}
        rot_steps = {"INCH": 0.3, "SLOW": 1.2, "MED": 3.0, "FAST": 6.5}

        mult = 2.0 if high_speed and speed_level != "INCH" else 1.0
        sgn = float(direction)

        if coord_mode == "JOINT":
            q[axis_idx] += sgn * joint_steps.get(speed_level, 2.8) * mult
            return self.clamp_joints(q)

        T_cur = self.forward_kinematics(q, in_world=False)[-1]
        p_cur = T_cur[:3, 3].copy()
        R_cur = T_cur[:3, :3].copy()
        dp = lin_steps.get(speed_level, 5.5) * mult * sgn
        dr = rot_steps.get(speed_level, 3.0) * mult * sgn

        if coord_mode == "CART":
            if axis_idx < 3:
                p_cur[axis_idx] += dp
            else:
                d_rpy = [0.0, 0.0, 0.0]
                d_rpy[axis_idx - 3] = dr
                R_cur = rpy_deg_to_rotation(*d_rpy) @ R_cur
        elif coord_mode == "TOOL":
            if axis_idx < 3:
                v_tool = np.zeros(3)
                v_tool[axis_idx] = dp
                p_cur = p_cur + R_cur @ v_tool
            else:
                d_rpy = [0.0, 0.0, 0.0]
                d_rpy[axis_idx - 3] = dr
                R_cur = R_cur @ rpy_deg_to_rotation(*d_rpy)
        elif coord_mode == "USER":
            R_u = self.T_user[:3, :3]
            if axis_idx < 3:
                v_u = np.zeros(3)
                v_u[axis_idx] = dp
                p_cur = p_cur + R_u @ v_u
            else:
                d_rpy = [0.0, 0.0, 0.0]
                d_rpy[axis_idx - 3] = dr
                R_cur = (R_u @ rpy_deg_to_rotation(*d_rpy) @ R_u.T) @ R_cur

        return self.inverse_kinematics(p_cur, R_cur, q_init_deg=q, in_world=False)
