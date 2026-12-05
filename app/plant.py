#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plant.py — Mô hình vật lý trạm thực hành 3 Robot (R1 Gắp cấp phôi, R2 Hàn nắp, R3 Nhận diện & Đóng thùng),
tọa độ thiết bị, hệ thống cảm biến quang / từ / Camera AI nhận diện hình dạng (Hộp / Chai)
và BỘ KIỂM TRA GIỚI HẠN CHẠM ĐIỂM / CHỐNG VA CHẠM 3D (Signed Distance Capsule-vs-Obstacle):
  - Mọi bộ phận của 3 Robot R1, R2, R3 (cánh tay dưới L, tay trên U/R, cổ tay B/T, đầu kẹp/mỏ hàn, phôi đang kẹp)
    và cụm trượt Gantry (B1, C1) đều được mô hình hóa bằng hình viên nang (Capsule) & điểm mẫu 3D.
  - Mọi vật cản (Mặt bàn, Băng tải, Thành chắn, 8 Cọc cảm biến, Trụ Camera AI, Bàn Palette, Mâm xoay A1,
    2 Cột Gantry, Dầm ngang B1, Trục đứng C1, 2 Dàn con lăn xuất hàng, 2 Thùng đóng gói Hộp/Chai,
    Đế 3 Robot, Phôi trên trạm và các cánh tay Robot còn lại) đều có hàm khoảng cách có dấu sd(p) chính xác.
"""

import math
import numpy as np
from .kin import MotoMini6DOF

# ==============================================================================
# HẰNG SỐ HÌNH HỌC TRẠM 3 ROBOT ĐÃ TÁCH VÙNG AN TOÀN (KHÔNG CHỒNG LẤP CƠ KHÍ)
# ==============================================================================
TABLE_TOP_Z = -42.0
TOL_MM = 0.8   # Dung sai tiếp xúc bề mặt cho phép (mm)

# 1. Tọa độ đế 3 Robot Yaskawa MotoMINI 6-DOF
R1_BASE_XYZ = (15.0, -45.0, 0.0)     # R1: Gắp cấp phôi từ Palette lên Băng tải / Mâm xoay
R1_BASE_YAW = 0.0

R2_BASE_XYZ = (415.0, 275.0, 0.0)    # R2: Hàn 4 cạnh nắp hộp vuông (MOVL) / Hàn 360° nắp chai (MOVC)
R2_BASE_YAW = 180.0

R3_BASE_XYZ = (215.0, 565.0, 0.0)    # R3: Nhận sản phẩm sau hàn tại cuối băng tải -> Phân loại vào 2 Thùng riêng
R3_BASE_YAW = -90.0
R3_HOME_Q = np.array([0.0, -24.0, -26.0, 0.0, -40.0, 0.0], dtype=float)

# 2. Bàn cấp phôi Palette (A1, A2, A3, B, C) phía trước R1 (-Y)
PAL_X, PAL_Y, PAL_TOP_Z = 25.0, -230.0, -18.0
PAL_W, PAL_L, PAL_H = 206.0, 146.0, 24.0
PALETTE_SLOTS = {
    "A1": (np.array([-37.0, -262.0, PAL_TOP_Z]), 0.0),
    "A2": (np.array([ 25.0, -262.0, PAL_TOP_Z]), 0.0),
    "A3": (np.array([ 87.0, -262.0, PAL_TOP_Z]), 0.0),
    "B":  (np.array([ -7.0, -196.0, PAL_TOP_Z]), 90.0),
    "C":  (np.array([ 73.0, -196.0, PAL_TOP_Z]), 45.0),
}

# 3. Băng tải xanh trung tâm (dọc trục Y tại X = 215, mặt băng Z = 0)
CONV_X = 215.0
CONV_Y0, CONV_Y1 = -265.0, 425.0
CONV_BELT_W = 96.0
CONV_TOP_Z = 0.0

# 4 Cổng cảm biến thu-phát hồng ngoại / laser dọc băng tải + Trạm Camera AI Nhận diện
Y_DROP = -125.0       # S_IN_DROP : đầu vào băng tải nhận hộp từ R1
Y_CONV_PICK = -65.0   # S_CONV    : vị trí gắp trên băng tải (DI_11 Bài 2 & 3)
Y_WELD = 275.0        # S_WELD    : trạm hàn nắp hộp R2
Y_EXIT = 385.0        # S_EXIT + S_VISION : trạm dừng kiểm tra hình dạng (Hộp/Chai) & điểm gắp của R3
TRAY_Y = 520.0        # Tọa độ Y của 2 tuyến băng tải con lăn đóng thùng xuất xưởng

# 5. Cụm 2 Thùng Đóng Gói Xuất Hàng Riêng Biệt (Trái = SP Hàn Vuông, Phải = SP Hàn Tròn)
CARTON_CAPACITY = 4
CARTON_FLOOR_Z = -11.0     # Mặt đáy trong lòng thùng chứa (trên dàn con lăn Z = -14 mm)
CARTON_RIM_Z = 13.0        # Cao độ mép thành thùng (thấp hơn mặt nắp hộp để ngàm R3 hạ kẹp thoáng 100%)
CARTON_OUTER_W = 136.0     # Kích thước phủ bì X (mm)
CARTON_OUTER_L = 152.0     # Kích thước phủ bì Y (mm)

BOX_SQ_HOME_XY = (35.0, 520.0)    # Tâm Thùng 1 (SP Hàn Vuông) bên trái R3 -> trượt xuất đi theo hướng -X
BOX_CYL_HOME_XY = (395.0, 520.0)  # Tâm Thùng 2 (SP Hàn Tròn) bên phải R3 -> trượt xuất đi theo hướng +X

# Tọa độ 4 ô ngăn xếp 2x2 tương đối so với tâm từng thùng (đảm bảo khe hở >= 8 mm cho ngàm Gripper R3)
CARTON_SQ_SLOTS_REL = [
    (-30.0, -34.0),
    ( 30.0, -34.0),
    (-30.0,  34.0),
    ( 30.0,  34.0),
]
CARTON_CYL_SLOTS_REL = [
    (-31.0, -31.0),
    ( 31.0, -31.0),
    (-31.0,  31.0),
    ( 31.0,  31.0),
]

# Camera AI Nhận diện Hình dạng (Hộp/Chai) & Chất lượng Mối hàn (OK/NG)
VISION_CAM_XYZ = (146.0, 332.0, 122.0)

# Thùng Phế phẩm Đỏ (NG / REJECT BIN) cho sản phẩm lỗi mối hàn đặt tại (62, 402) thoáng 100% khỏi Trụ Camera AI
REJECT_BIN_XY = (62.0, 402.0)
REJECT_BIN_FLOOR_Z = -38.0
REJECT_BIN_RIM_Z = -16.0

# 6. Cụm Mâm xoay phân độ A1, Ổ Cấp Nắp Tự động & Hệ cổng trượt B1 - C1:
TT_X, TT_Y, TT_TOP_Z = -25.0, 105.0, 0.0
TT_RADIUS = 72.0
TT_NEST_R = 40.0

LID_MAG_XY = (88.0, 145.0)         # Ổ cấp nắp tự động nằm đúng trên trục Gantry Y=145 (giữa Mâm xoay & Băng tải)
LID_MAG_TOP_Z = 6.0

GANTRY_COL1_XY = (-112.0, 178.0)
GANTRY_COL2_XY = ( 132.0, 178.0)
GANTRY_BEAM_Y = 178.0
GANTRY_BEAM_Z = 236.0
GANTRY_X0 = 215.0
GANTRY_Y = 145.0
GANTRY_PARK_B1 = -10.0
GANTRY_LID_B1 = -127.0             # 215 - 127 = 88.0 mm (trùng tâm Ổ cấp nắp LID_MAG_XY!)
GANTRY_PICK_B1 = -240.0            # 215 - 240 = -25.0 mm (trùng tâm ổ sau Mâm xoay A1!)
GANTRY_MAG_Z0 = 86.0

# 7. Tuyến Xe tự hành AGV & Kệ Kho Thành phẩm dưới sàn nhà máy (Z_FLOOR = -260 mm)
FACTORY_FLOOR_Z = -260.0
AGV_DECK_Z = -192.0                # Mặt bàn con lăn trên lưng xe AGV (cao 68 mm so với sàn -260)
AGV_DOCK_XY = (195.0, -485.0)      # Trạm sạc chờ AGV phía trước buồng máy
AGV_LANE_Y = -485.0
AGV_LEFT_X = -255.0
AGV_RIGHT_X = 655.0
AGV_PICK_SQ_XY = (-255.0, 520.0)   # Điểm AGV đón Thùng Vuông đầy ở cuối băng tải trái
AGV_PICK_CYL_XY = (655.0, 520.0)   # Điểm AGV đón Thùng Chai đầy ở cuối băng tải phải
AGV_UNLOAD_XY = (-255.0, 120.0)    # Điểm AGV trả thùng hàng vào Kệ Kho Thành Phẩm
WAREHOUSE_RACK_XY = (-455.0, 120.0)


# ==============================================================================
# HÀM KHOẢNG CÁCH CÓ DẤU 3D (SIGNED DISTANCE FUNCTIONS)
# ==============================================================================
def sd_box(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Khoảng cách có dấu từ điểm p(3,) tới hình hộp trục [lo, hi] (âm nếu nằm bên trong hộp)."""
    c = (lo + hi) * 0.5
    h = (hi - lo) * 0.5
    d = np.abs(p - c) - h
    outside = np.maximum(d, 0.0)
    out_dist = math.sqrt(float(outside[0] * outside[0] + outside[1] * outside[1] + outside[2] * outside[2]))
    return out_dist if out_dist > 0.0 else float(max(d[0], d[1], d[2]))


def sd_cyl_z(p: np.ndarray, cx: float, cy: float, r: float, z0: float, z1: float) -> float:
    """Khoảng cách có dấu từ điểm p(3,) tới hình trụ đứng tâm (cx, cy), bán kính r, cao [z0, z1]."""
    dr = math.hypot(float(p[0]) - cx, float(p[1]) - cy) - r
    dz = max(z0 - float(p[2]), float(p[2]) - z1)
    if dr <= 0.0 and dz <= 0.0:
        return max(dr, dz)
    return math.hypot(max(dr, 0.0), max(dz, 0.0))


def segment_segment_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray):
    """Khoảng cách ngắn nhất giữa 2 đoạn thẳng 3D [a0, a1] và [b0, b1] + trung điểm tiếp xúc."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    sN, sD = D, D
    tN, tD = D, D

    if D < 1e-7:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < 1e-7 else sN / sD
    tc = 0.0 if abs(tN) < 1e-7 else tN / tD
    pa = a0 + sc * u
    pb = b0 + tc * v
    return float(np.linalg.norm(pa - pb)), 0.5 * (pa + pb)


class BoxObstacle:
    __slots__ = ("name", "lo", "hi", "c", "rad", "tag")

    def __init__(self, name: str, lo, hi, tag: str = "env"):
        self.name = name
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(hi, dtype=float)
        self.c = (self.lo + self.hi) * 0.5
        self.rad = float(np.linalg.norm(self.hi - self.lo)) * 0.5
        self.tag = tag

    def sd(self, p: np.ndarray) -> float:
        return sd_box(p, self.lo, self.hi)


class CylObstacle:
    __slots__ = ("name", "cx", "cy", "r", "z0", "z1", "c", "rad", "tag")

    def __init__(self, name: str, cx: float, cy: float, r: float, z0: float, z1: float, tag: str = "env"):
        self.name = name
        self.cx = float(cx)
        self.cy = float(cy)
        self.r = float(r)
        self.z0 = float(z0)
        self.z1 = float(z1)
        self.c = np.array([self.cx, self.cy, (self.z0 + self.z1) * 0.5], dtype=float)
        self.rad = math.hypot(self.r, (self.z1 - self.z0) * 0.5)
        self.tag = tag

    def sd(self, p: np.ndarray) -> float:
        return sd_cyl_z(p, self.cx, self.cy, self.r, self.z0, self.z1)


def _build_static_obstacles():
    obs = [
        # Bàn Palette
        BoxObstacle("Bàn Palette",
                    [PAL_X - PAL_W * 0.5, PAL_Y - PAL_L * 0.5, TABLE_TOP_Z],
                    [PAL_X + PAL_W * 0.5, PAL_Y + PAL_L * 0.5, PAL_TOP_Z]),
        BoxObstacle("Cảm biến S_PAL", [16.0, -313.0, -32.0], [34.0, -301.0, 5.0]),

        # Thân & Mặt băng tải + 2 Thành chắn hai bên
        BoxObstacle("Mặt băng tải", [166.0, CONV_Y0, TABLE_TOP_Z], [264.0, CONV_Y1, CONV_TOP_Z]),
        BoxObstacle("Thành băng tải trái", [158.0, CONV_Y0, -24.0], [164.5, CONV_Y1, 3.2]),
        BoxObstacle("Thành băng tải phải", [265.5, CONV_Y0, -24.0], [272.0, CONV_Y1, 3.2]),
        BoxObstacle("Động cơ băng tải", [272.0, 340.0, -36.0], [368.0, 386.0, -1.0]),

        # Trụ Camera AI nhận diện sản phẩm Hộp / Chai + Thùng Phế phẩm NG + Ổ cấp nắp Gantry
        BoxObstacle("Trụ Camera AI Nhận diện", [114.0, 310.0, TABLE_TOP_Z], [146.0, 342.0, 136.0]),
        BoxObstacle("Thùng Phế phẩm Đỏ (NG)",
                    [REJECT_BIN_XY[0] - 34.0, REJECT_BIN_XY[1] - 34.0, TABLE_TOP_Z],
                    [REJECT_BIN_XY[0] + 34.0, REJECT_BIN_XY[1] + 34.0, REJECT_BIN_RIM_Z]),
        BoxObstacle("Ổ cấp nắp hộp Gantry",
                    [LID_MAG_XY[0] - 25.0, LID_MAG_XY[1] - 30.0, TABLE_TOP_Z],
                    [LID_MAG_XY[0] + 25.0, LID_MAG_XY[1] + 30.0, LID_MAG_TOP_Z]),

        # 2 Băng tải con lăn đỡ Thùng đóng gói xuất hàng (Trái: Vuông, Phải: Tròn) + Đáy lòng thùng
        BoxObstacle("Dàn con lăn & Đáy Thùng Vuông",
                    [-165.0, BOX_SQ_HOME_XY[1] - 76.0, TABLE_TOP_Z],
                    [ 108.0, BOX_SQ_HOME_XY[1] + 76.0, CARTON_FLOOR_Z]),
        BoxObstacle("Dàn con lăn & Đáy Thùng Chai",
                    [ 322.0, BOX_CYL_HOME_XY[1] - 76.0, TABLE_TOP_Z],
                    [ 585.0, BOX_CYL_HOME_XY[1] + 76.0, CARTON_FLOOR_Z]),

        # Mâm xoay A1 & Cảm biến mâm xoay
        CylObstacle("Mâm xoay A1", TT_X, TT_Y, TT_RADIUS, TABLE_TOP_Z, TT_TOP_Z),
        BoxObstacle("Cảm biến gốc A1 (DI_10)", [TT_X - TT_RADIUS - 14.0, TT_Y - 7.0, -22.0], [TT_X - TT_RADIUS - 2.0, TT_Y + 7.0, 6.0]),
        BoxObstacle("Cảm biến phôi Mâm xoay", [TT_X - 7.0, TT_Y - TT_RADIUS - 14.0, -22.0], [TT_X + 7.0, TT_Y - TT_RADIUS - 2.0, 6.0]),

        # Kết cấu cố định Hệ thanh trượt vuông góc B1 - C1
        BoxObstacle("Cột trụ trái Gantry",
                    [GANTRY_COL1_XY[0] - 16.0, GANTRY_COL1_XY[1] - 16.0, TABLE_TOP_Z],
                    [GANTRY_COL1_XY[0] + 16.0, GANTRY_COL1_XY[1] + 16.0, 250.0], tag="gantry_static"),
        BoxObstacle("Cột trụ phải Gantry",
                    [GANTRY_COL2_XY[0] - 16.0, GANTRY_COL2_XY[1] - 16.0, TABLE_TOP_Z],
                    [GANTRY_COL2_XY[0] + 16.0, GANTRY_COL2_XY[1] + 16.0, 250.0], tag="gantry_static"),
        BoxObstacle("Dầm ngang Trục B1",
                    [-126.0, GANTRY_BEAM_Y - 14.0, GANTRY_BEAM_Z - 13.0],
                    [ 238.0, GANTRY_BEAM_Y + 14.0, GANTRY_BEAM_Z + 13.0], tag="gantry_static"),

        # Đế cố định của 3 Robot R1, R2, R3
        BoxObstacle("Đế Robot R1",
                    [R1_BASE_XYZ[0] - 88.0, R1_BASE_XYZ[1] - 58.0, TABLE_TOP_Z],
                    [R1_BASE_XYZ[0] + 55.0, R1_BASE_XYZ[1] + 58.0, 58.0], tag="r1_base"),
        BoxObstacle("Đế Robot R2",
                    [R2_BASE_XYZ[0] - 55.0, R2_BASE_XYZ[1] - 58.0, TABLE_TOP_Z],
                    [R2_BASE_XYZ[0] + 88.0, R2_BASE_XYZ[1] + 58.0, 58.0], tag="r2_base"),
        BoxObstacle("Đế Robot R3",
                    [R3_BASE_XYZ[0] - 58.0, R3_BASE_XYZ[1] - 55.0, TABLE_TOP_Z],
                    [R3_BASE_XYZ[0] + 58.0, R3_BASE_XYZ[1] + 88.0, 58.0], tag="r3_base"),
    ]

    # 8 Cọc cảm biến quang dọc 2 bên băng tải
    gate_names = [
        (Y_DROP, "S_DROP"),
        (Y_CONV_PICK, "S_CONV"),
        (Y_WELD, "S_WELD"),
        (Y_EXIT, "S_EXIT"),
    ]
    for yg, gname in gate_names:
        obs.append(BoxObstacle(f"Cọc cảm biến {gname} (trái)", [151.0, yg - 5.5, -14.0], [162.5, yg + 5.5, 23.0]))
        obs.append(BoxObstacle(f"Cọc cảm biến {gname} (phải)", [267.5, yg - 5.5, -14.0], [279.0, yg + 5.5, 23.0]))

    return obs


STATIC_OBSTACLES = _build_static_obstacles()


class WorkpieceItem:
    """Đối tượng phôi / hộp sản phẩm có nắp trong không gian vật lý 3D."""

    def __init__(self, uid: int, pos_xyz, yaw_deg: float = 0.0, kind: str = "box_lid",
                 size=(44.0, 58.0, 34.0), has_lid: bool = True):
        self.uid = uid
        self.pos = np.asarray(pos_xyz, dtype=float)
        self.yaw_deg = float(yaw_deg)
        self.R_override = None
        self.kind = kind
        self.size = size
        self.has_lid = bool(has_lid)
        self.state = "idle"
        self.slot_name = ""
        self.carton_slot = -1
        self.welded = False
        self.weld_ok = True
        self.inspected_shape = ""     # "SQUARE" | "ROUND"
        self.inspected_quality = ""   # "OK" | "NG"
        self.counted_exit = False
        self.weld_seam_local = []


def build_robot_capsules(robot: MotoMini6DOF, q_deg, tool_type: str):
    """Tạo danh sách các hình viên nang (name, p_a, p_b, radius) bao quanh cánh tay & dụng cụ đầu cuối."""
    frames = robot.forward_kinematics(q_deg, in_world=True)
    _T0, T1, T2, _T3, T4, _T5, T6, T_tcp = frames
    p1, p2, p4, p6, ptcp = T1[:3, 3], T2[:3, 3], T4[:3, 3], T6[:3, 3], T_tcp[:3, 3]
    R6 = T6[:3, :3]

    p1_safe = p1 + 0.22 * (p2 - p1)
    caps = [
        ("Tay dưới (khâu L)", p1_safe, p2, 24.0),
        ("Khuỷu & Tay trên (khâu U/R)", p2, p4, 21.0),
        ("Cổ tay (khâu B/T)", p4, p6, 14.5),
    ]

    if tool_type == "gripper":
        palm_c = p6 + R6[:, 2] * 21.0
        jaw_l0 = p6 + R6 @ np.array([-28.5, 0.0, 24.0])
        jaw_l1 = p6 + R6 @ np.array([-28.5, 0.0, 47.0])
        jaw_r0 = p6 + R6 @ np.array([ 28.5, 0.0, 24.0])
        jaw_r1 = p6 + R6 @ np.array([ 28.5, 0.0, 47.0])
        caps.append(("Thân kẹp Gripper", p6, palm_c, 14.5))
        caps.append(("Ngàm kẹp trái", jaw_l0, jaw_l1, 3.0))
        caps.append(("Ngàm kẹp phải", jaw_r0, jaw_r1, 3.0))
    elif tool_type == "magnet":
        caps.append(("Đầu hút Nam châm", p6 + R6[:, 2] * 11.5, ptcp - R6[:, 2] * 11.5, 11.5))
    else:
        mid_torch = p6 + R6[:, 2] * 44.0
        caps.append(("Thân mỏ hàn", p6 + R6[:, 2] * 8.0, mid_torch, 10.0))
        caps.append(("Đầu bép hàn", mid_torch, ptcp - R6[:, 2] * 2.2, 2.2))

    return caps, T_tcp


def _build_carton_wall_obstacles(cx: float, cy: float, label: str):
    """Tạo 4 thành vách mỏng của thùng đóng gói để bảo vệ Jog tay không đâm xuyên thành thùng."""
    hw = CARTON_OUTER_W * 0.5
    hl = CARTON_OUTER_L * 0.5
    t = 3.5
    z0, z1 = CARTON_FLOOR_Z, CARTON_RIM_Z
    return [
        BoxObstacle(f"Thành trước {label}", [cx - hw, cy - hl, z0], [cx + hw, cy - hl + t, z1]),
        BoxObstacle(f"Thành sau {label}",   [cx - hw, cy + hl - t, z0], [cx + hw, cy + hl, z1]),
        BoxObstacle(f"Thành trái {label}",  [cx - hw, cy - hl, z0], [cx - hw + t, cy + hl, z1]),
        BoxObstacle(f"Thành phải {label}",  [cx + hw - t, cy - hl, z0], [cx + hw, cy + hl, z1]),
    ]


def check_robot_collision(
    robot_idx: int,
    robot: MotoMini6DOF,
    q_deg,
    tool_type: str,
    other_robots_list: list,
    b1_mm: float,
    c1_mm: float,
    items: list,
    held_item: WorkpieceItem = None,
    sq_carton_dx: float = 0.0,
    cyl_carton_dx: float = 0.0,
):
    """
    Tính độ xuyên lún lớn nhất của Robot `robot_idx` (0=R1, 1=R2, 2=R3) so với toàn bộ môi trường,
    2 Thùng đóng gói Hộp/Chai, trục Gantry B1/C1, phôi trên trạm và 2 Robot còn lại.
    """
    caps, T_tcp = build_robot_capsules(robot, q_deg, tool_type)
    base_tags = ("r1_base", "r2_base", "r3_base")
    own_base_tag = base_tags[robot_idx] if 0 <= robot_idx < 3 else ""

    obs = [o for o in STATIC_OBSTACLES if o.tag != own_base_tag]
    obs.extend(_build_carton_wall_obstacles(BOX_SQ_HOME_XY[0] + sq_carton_dx, BOX_SQ_HOME_XY[1], "Thùng Vuông"))
    obs.extend(_build_carton_wall_obstacles(BOX_CYL_HOME_XY[0] + cyl_carton_dx, BOX_CYL_HOME_XY[1], "Thùng Chai"))

    gx = GANTRY_X0 + float(b1_mm)
    gz_mag = GANTRY_MAG_Z0 + float(c1_mm)
    obs.append(BoxObstacle("Cụm xe trượt Trục B1",
                           [gx - 17.0, GANTRY_Y - 12.0, 208.0],
                           [gx + 17.0, GANTRY_BEAM_Y + 14.0, 246.0]))
    obs.append(CylObstacle("Trục đứng Nam châm C1", gx, GANTRY_Y, 12.0, gz_mag, 212.0))

    for it in items:
        if it is held_item:
            continue
        sx = max(8.0, it.size[0] - 4.4)
        sy = max(8.0, it.size[1] - 4.4)
        sz = max(6.0, it.size[2] - 3.2)
        if it.kind == "cyl_lid":
            obs.append(CylObstacle(
                f"Hộp trụ #{it.uid}", it.pos[0], it.pos[1], sx * 0.5,
                it.pos[2] - it.size[2] * 0.5, it.pos[2] + it.size[2] * 0.5 - 2.2
            ))
        else:
            ang = math.radians(it.yaw_deg)
            if abs(math.sin(2.0 * ang)) > 0.2:
                r_eq = min(sx, sy) * 0.5
                obs.append(CylObstacle(
                    f"Phôi #{it.uid}", it.pos[0], it.pos[1], r_eq,
                    it.pos[2] - it.size[2] * 0.5, it.pos[2] + it.size[2] * 0.5 - 2.0
                ))
            else:
                if abs(math.sin(ang)) > 0.7:
                    sx, sy = sy, sx
                obs.append(BoxObstacle(
                    f"Hộp sản phẩm #{it.uid}",
                    [it.pos[0] - sx * 0.5, it.pos[1] - sy * 0.5, it.pos[2] - it.size[2] * 0.5],
                    [it.pos[0] + sx * 0.5, it.pos[1] + sy * 0.5, it.pos[2] + sz - it.size[2] * 0.5],
                ))

    best_pen = -1e9
    best_part = ""
    best_obs = ""
    best_pt = T_tcp[:3, 3].copy()

    # 1. Kiểm tra từng viên nang của Robot với Mặt bàn & các vật cản 3D
    for cname, pa, pb, rad in caps:
        seg_len = float(np.linalg.norm(pb - pa))
        mid = 0.5 * (pa + pb)
        bound_r = seg_len * 0.5 + rad

        low_pt = pa if pa[2] <= pb[2] else pb
        pen_table = TABLE_TOP_Z - (float(low_pt[2]) - rad)
        if pen_table > best_pen:
            best_pen = pen_table
            best_part = cname
            best_obs = "Mặt bàn đế trạm"
            best_pt = np.array([low_pt[0], low_pt[1], TABLE_TOP_Z])

        n_samples = max(2, int(seg_len / max(rad * 0.55, 5.0)) + 1)
        sample_pts = None
        for o in obs:
            if float(np.linalg.norm(o.c - mid)) > o.rad + bound_r + 2.0:
                continue
            if sample_pts is None:
                u_arr = np.linspace(0.0, 1.0, n_samples)
                sample_pts = [pa + u * (pb - pa) for u in u_arr]
            for sp in sample_pts:
                d_val = o.sd(sp)
                pen = rad - d_val
                if pen > best_pen:
                    best_pen = pen
                    best_part = cname
                    best_obs = o.name
                    best_pt = sp.copy()

    # 2. Nếu Robot đang kẹp giữ phôi: kiểm tra đáy phôi đang kẹp không đập xuyên băng tải / đáy thùng / bàn
    if held_item is not None:
        offset_z = held_item.size[2] * (0.18 if tool_type == "gripper" else 0.5)
        c_held = T_tcp[:3, 3] + T_tcp[:3, 2] * offset_z
        bot_pt = c_held - np.array([0.0, 0.0, held_item.size[2] * 0.5 - 1.5])
        for o in obs:
            if float(np.linalg.norm(o.c - bot_pt)) > o.rad + 35.0:
                continue
            pen = -o.sd(bot_pt)
            if pen > best_pen:
                best_pen = pen
                best_part = "Phôi đang kẹp"
                best_obs = o.name
                best_pt = bot_pt.copy()

    # 3. Kiểm tra va chạm trực tiếp với các cánh tay Robot còn lại (R1, R2, R3)
    for other_rob, other_q, other_tool in other_robots_list:
        other_caps, _ = build_robot_capsules(other_rob, other_q, other_tool)
        other_label = other_rob.name
        for cname, pa, pb, rad_a in caps:
            for oname, qa, qb, rad_b in other_caps:
                dist, mid_hit = segment_segment_dist(pa, pb, qa, qb)
                pen = (rad_a + rad_b) - dist
                if pen > best_pen:
                    best_pen = pen
                    best_part = cname
                    best_obs = f"{other_label} ({oname})"
                    best_pt = mid_hit

    return best_pen, best_part, best_obs, best_pt


def check_gantry_collision(
    b1_mm: float,
    c1_mm: float,
    robots_all: list,
    items: list,
    gantry_held_item: WorkpieceItem = None,
):
    """Kiểm tra va chạm của cụm trục trượt B1/C1 với mặt băng tải, mâm xoay, phôi và cả 3 Robot."""
    gx = GANTRY_X0 + float(b1_mm)
    gz_mag = GANTRY_MAG_Z0 + float(c1_mm)
    pa = np.array([gx, GANTRY_Y, 210.0])
    pb = np.array([gx, GANTRY_Y, gz_mag + 3.0])
    rad_g = 11.5

    best_pen = -1e9
    best_part = "Trục đứng Nam châm C1"
    best_obs = ""
    best_pt = np.array([gx, GANTRY_Y, gz_mag])

    if gz_mag < 0.5:
        best_pen = 0.5 - gz_mag
        best_obs = "Mặt băng tải / Mâm xoay (Z=0)"

    for it in items:
        if it is gantry_held_item:
            continue
        if math.hypot(it.pos[0] - gx, it.pos[1] - GANTRY_Y) < (it.size[0] * 0.5 + rad_g - 2.0):
            top_it = it.pos[2] + it.size[2] * 0.5 - 1.2
            if gz_mag < top_it:
                pen = top_it - gz_mag
                if pen > best_pen:
                    best_pen = pen
                    best_obs = f"Phôi #{it.uid}"
                    best_pt = np.array([gx, GANTRY_Y, top_it])

    for rob, q_r, t_r in robots_all:
        rcaps, _ = build_robot_capsules(rob, q_r, t_r)
        for cname, ra, rb, rad_r in rcaps:
            dist, mid_hit = segment_segment_dist(pa, pb, ra, rb)
            pen = (rad_g + rad_r) - dist
            if pen > best_pen:
                best_pen = pen
                best_obs = f"{rob.name} ({cname})"
                best_pt = mid_hit

    return best_pen, best_part, best_obs, best_pt
