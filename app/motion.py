#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
motion.py — Bộ phát quỹ đạo nội suy chuyển động khớp & Descartes (MOVJ, MOVL, MOVC)
cho YRC1000micro ảo với quy luật vận tốc hình thang / S-curve mượt mà.
"""

import math
import numpy as np
from .mathx import slerp_rotation
from .kin import MotoMini6DOF


def smooth_step_profile(n_steps: int) -> np.ndarray:
    """Quy luật tăng/giảm tốc mượt mà s(t) = 3t^2 - 2t^3 cho chuyển động điểm-tới-điểm."""
    t = np.linspace(0.0, 1.0, max(2, int(n_steps)))
    return t * t * (3.0 - 2.0 * t)


def interpolate_movj(q_start_deg, q_end_deg, n_steps=28):
    """Nội suy khớp MOVJ với biên dạng vận tốc mượt."""
    q0 = np.asarray(q_start_deg, dtype=float)
    q1 = np.asarray(q_end_deg, dtype=float)
    s_arr = smooth_step_profile(n_steps)
    return [q0 + s * (q1 - q0) for s in s_arr]


def interpolate_movl(robot: MotoMini6DOF, p_start, R_start, p_end, R_end,
                     q_seed_deg, n_steps=24, in_world=True, constant_speed=False):
    """Nội suy đường thẳng Descartes MOVL kết hợp SLERP hướng."""
    p0 = np.asarray(p_start, dtype=float)
    p1 = np.asarray(p_end, dtype=float)
    s_arr = np.linspace(0.0, 1.0, max(2, int(n_steps))) if constant_speed else smooth_step_profile(n_steps)
    traj = []
    q_prev = np.asarray(q_seed_deg, dtype=float).copy()
    for s in s_arr:
        p_s = (1.0 - s) * p0 + s * p1
        R_s = slerp_rotation(R_start, R_end, s)
        q_prev = robot.inverse_kinematics(p_s, R_s, q_init_deg=q_prev, in_world=in_world)
        traj.append(q_prev.copy())
    return traj


def interpolate_movc_full_circle(robot: MotoMini6DOF, center_xyz, radius, start_angle_rad,
                                 R_func, q_seed_deg, n_steps=72):
    """Nội suy cung tròn liên tục MOVC 360 độ (hàn nắp hộp trụ tròn)."""
    cx, cy, cz = center_xyz
    angles = np.linspace(start_angle_rad, start_angle_rad + 2.0 * math.pi, max(8, int(n_steps)))
    traj = []
    q_prev = np.asarray(q_seed_deg, dtype=float).copy()
    for ang in angles:
        p_s = np.array([cx + radius * math.cos(ang), cy + radius * math.sin(ang), cz], dtype=float)
        R_s = R_func(ang)
        q_prev = robot.inverse_kinematics(p_s, R_s, q_init_deg=q_prev, in_world=True)
        traj.append(q_prev.copy())
    return traj
