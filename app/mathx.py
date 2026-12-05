#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mathx.py — Thư viện toán học hình học không gian SE(3), ma trận quay Euler ZYX và nội suy SLERP.
Đơn vị giao diện: mm và độ (deg); tính toán lượng giác bên trong: radian.
"""

import math
import numpy as np


def rotx(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0],
                     [0.0,   c,  -s],
                     [0.0,   s,   c]], dtype=float)


def roty(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[  c, 0.0,   s],
                     [0.0, 1.0, 0.0],
                     [ -s, 0.0,   c]], dtype=float)


def rotz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[  c,  -s, 0.0],
                     [  s,   c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)


def tf(R=None, p=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Tạo ma trận biến đổi đồng nhất 4x4 từ ma trận quay 3x3 và vector tịnh tiến 3x1."""
    T = np.eye(4, dtype=float)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def tinv(T: np.ndarray) -> np.ndarray:
    """Nghịch đảo nhanh ma trận biến đổi đồng nhất SE(3)."""
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4, dtype=float)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -(R.T @ p)
    return Ti


def dh_standard(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """Ma trận Denavit-Hartenberg chuẩn (Standard DH)."""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def rpy_deg_to_rotation(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Chuyển góc Roll-Pitch-Yaw (Rx, Ry, Rz - chuẩn Yaskawa ZYX) sang ma trận quay 3x3."""
    return rotz(math.radians(rz_deg)) @ roty(math.radians(ry_deg)) @ rotx(math.radians(rx_deg))


def rotation_to_rpy_deg(R: np.ndarray) -> np.ndarray:
    """Trích xuất góc (Rx, Ry, Rz) tính bằng độ từ ma trận quay 3x3."""
    sy = -float(R[2, 0])
    sy = max(-1.0, min(1.0, sy))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-6:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        rz = 0.0
    return np.degrees([rx, ry, rz])


def rotation_error_vec(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Vector sai lệch hướng 3x1 trong hệ quy chiếu gốc dùng cho IK lặp."""
    R_err = R_des @ R_cur.T
    tr = max(-1.0, min(3.0, float(np.trace(R_err))))
    cos_ang = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    ang = math.acos(cos_ang)
    if ang < 1e-7:
        return np.zeros(3, dtype=float)
    denom = 2.0 * math.sin(ang)
    if abs(denom) < 1e-7:
        return 0.5 * np.array([R_err[2, 1] - R_err[1, 2],
                               R_err[0, 2] - R_err[2, 0],
                               R_err[1, 0] - R_err[0, 1]], dtype=float)
    axis = np.array([R_err[2, 1] - R_err[1, 2],
                     R_err[0, 2] - R_err[2, 0],
                     R_err[1, 0] - R_err[0, 1]], dtype=float) / denom
    return axis * ang


def slerp_rotation(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    """Nội suy cầu tuyến tính (SLERP) giữa hai ma trận quay R0 và R1 với s thuộc [0, 1]."""
    R_rel = R0.T @ R1
    tr = max(-1.0, min(3.0, float(np.trace(R_rel))))
    ang = math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))
    if ang < 1e-6:
        return R0.copy()
    axis = np.array([R_rel[2, 1] - R_rel[1, 2],
                     R_rel[0, 2] - R_rel[2, 0],
                     R_rel[1, 0] - R_rel[0, 1]], dtype=float) / (2.0 * math.sin(ang))
    ang_s = ang * float(s)
    K = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]], dtype=float)
    R_step = np.eye(3) + math.sin(ang_s) * K + (1.0 - math.cos(ang_s)) * (K @ K)
    return R0 @ R_step


def make_tool_down_rotation(yaw_deg: float = 0.0) -> np.ndarray:
    """Tư thế đầu công tác chúc thẳng đứng xuống mặt bàn (-Z world), xoay quanh Z góc yaw_deg."""
    return rotz(math.radians(yaw_deg)) @ rotx(math.pi)


def make_tilted_weld_rotation(z_vec, x_hint=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Tạo ma trận quay mỏ hàn nghiêng theo vector trục mỏ z_vec."""
    z = np.asarray(z_vec, dtype=float)
    z /= np.linalg.norm(z)
    xh = np.asarray(x_hint, dtype=float)
    if abs(float(np.dot(z, xh))) > 0.95:
        xh = np.array([1.0, 0.0, 0.0], dtype=float)
    y = np.cross(z, xh)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])
