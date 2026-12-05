#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
station.py — Bộ điều khiển Nhà máy Thông minh khép kín (chu kỳ 25 ms):
  1. Công đoạn Lắp ghép Phôi – Nắp:
     R1 gắp thân hộp mở từ Palette A1–A3 -> đặt lên Mâm xoay A1 -> Mâm xoay quay 180° ->
     Cầu trục Gantry B1–C1 hút nắp từ Ổ Cấp Nắp (88, 145) ép đậy khít lên thân hộp rồi chuyển sang Băng tải.
  2. Công đoạn Viền mí kín nắp tự động (R2):
     Tự động chọn quỹ đạo Viền mí 4 cạnh thẳng MOVL (hộp thiếc bánh kẹo) hoặc Viền mí tròn 360° MOVC (lon đồ hộp thiếc).
  3. Công đoạn Kiểm tra Chất lượng & Hình dạng bằng Camera AI (OK/NG + Hộp Thiếc/Lon Đồ Hộp) & Phân loại (R3):
     - Nếu Lỗi viền mí (NG) -> R3 loại riêng vào Thùng Phế phẩm Đỏ (REJECT BIN).
     - Nếu Đạt chuẩn (OK) -> R3 phân loại vào Thùng Hộp Thiếc (Trái) hoặc Thùng Lon Đồ Hộp (Phải).
  4. Công đoạn Xuất hàng & Xe tự hành AGV nhập Kho Thành Phẩm:
     Khi thùng đủ 4/4 sản phẩm (hoặc bấm Xuất thùng), thùng trượt ra đầu dàn con lăn và gọi Xe tự hành AGV
     chạy theo vạch dẫn hướng đến nhận thùng chở về xếp lên Kệ Kho Thành Phẩm 2 tầng!
"""

import math
import queue
import threading
import time
from collections import deque
import numpy as np

from .mathx import make_tool_down_rotation, make_tilted_weld_rotation, rpy_deg_to_rotation
from .kin import MotoMini6DOF
from .motion import interpolate_movj, interpolate_movl, interpolate_movc_full_circle
from .inform import build_mode_jobs
from .ladder import evaluate_interlock_lamps
from .mc import MachineControllerMP3300, ALM_CRASH
from .yrc import YRCState
from .hse import HSEServer
from .labs import LOGIC_MODES
from . import plant as P
from .plant import WorkpieceItem, check_robot_collision, check_gantry_collision, TOL_MM

DT = 0.025


class StationController:
    """Bộ điều khiển trung tâm Nhà máy Thông minh 3 Robot + Gantry Lắp nắp + Camera AI OK/NG + Xe tự hành AGV."""

    LOGIC_MODES = LOGIC_MODES
    PALETTE_SLOTS = P.PALETTE_SLOTS
    Y_DROP = P.Y_DROP
    Y_CONV_PICK = P.Y_CONV_PICK
    Y_WELD = P.Y_WELD
    Y_EXIT = P.Y_EXIT

    NG_RATE_MODES = [
        "Tự động mẫu (1/3 SP bị NG)",
        "0% (Tất cả đạt chuẩn OK)",
        "25% (1/4 SP bị NG)",
        "50% (1/2 SP bị NG)",
    ]

    def __init__(self, enable_hse: bool = True):
        self.r1 = MotoMini6DOF(base_xyz=P.R1_BASE_XYZ, base_yaw_deg=P.R1_BASE_YAW, tool_length=50.0, name="R1")
        self.r2 = MotoMini6DOF(base_xyz=P.R2_BASE_XYZ, base_yaw_deg=P.R2_BASE_YAW, tool_length=62.0, name="R2")
        self.r3 = MotoMini6DOF(base_xyz=P.R3_BASE_XYZ, base_yaw_deg=P.R3_BASE_YAW, tool_length=50.0, name="R3")
        self.yrc = YRCState()
        self.mc = MachineControllerMP3300()
        self.hse = HSEServer(self) if enable_hse else None

        self.cmd_q = queue.Queue()
        self.alive = False
        self.thread = None
        self._snap_lock = threading.Lock()
        self._latest_snap = None

        self.mode_idx = 0
        self.sim_running = True
        self.sim_time = 0.0
        self.speed_mult = 1.0
        self.completed_count = 0
        self.packed_sq_total = 0
        self.packed_cyl_total = 0
        self.rejected_ng_total = 0
        self.shipped_sq_cartons = 0
        self.shipped_cyl_cartons = 0
        self.agv_delivered_count = 0
        self.auto_refill = True
        self._refill_batch_idx = 0

        # Cấu hình mô phỏng kiểm lỗi viền mí OK / NG
        self.ng_rate_mode = self.NG_RATE_MODES[0]
        self.force_next_ng_flag = False
        self._weld_seq_counter = 0

        self.active_jog = None
        self.active_gantry_jog = None

        self.contact_msg = ""
        self.contact_pt_3d = None
        self.collision_count = 0

        self.q1 = np.zeros(6, dtype=float)
        self.q2 = np.zeros(6, dtype=float)
        self.q3 = P.R3_HOME_Q.copy()

        self.trail_r1 = deque(maxlen=220)
        self.trail_r2 = deque(maxlen=220)
        self.trail_r3 = deque(maxlen=220)
        self.planned_r1 = []
        self.planned_r2 = []
        self.planned_r3 = []
        self.target_pt_r1 = None
        self.target_pt_r2 = None
        self.target_pt_r3 = None

        self.cp_in = [False] * 8
        self.cp_out = [False] * 8
        self.io_in = [False] * 8
        self.io_out = [False] * 8
        self.r_in = [False] * 10
        self.r_out = [False] * 10
        self.pulse_timers = {}

        self.sensors = {
            "S_PAL": False,
            "S_IN_DROP": False,
            "S_CONV": False,
            "S_WELD": False,
            "S_EXIT": False,
            "S_VISION_SQ": False,
            "S_VISION_CYL": False,
            "S_VISION_NG": False,
            "S_ROT_PART": False,
            "S_HOME_A": True,
            "S_PART_R1": False,
            "S_PART_R3": False,
        }
        self.vision_status = "Chờ SP sau viền mí tại Camera AI..."

        self.conv_running = False
        self.conv_dir = 1.0
        self.turntable_target_deg = 0.0
        self.mag2_on = False
        self.gantry_phase = "IDLE"
        self.gantry_carrying_lid_kind = ""   # "" | "box_lid" | "cyl_lid" khi Gantry đang hút nắp rời đi lắp!

        # Trạng thái 2 Thùng Hàng trên bàn & Xe tự hành AGV dưới sàn nhà máy
        self.sq_carton_dx = 0.0
        self.sq_carton_phase = "READY"       # READY | DISPATCH_OUT | WAIT_AGV | SLIDE_NEW_IN
        self.cyl_carton_dx = 0.0
        self.cyl_carton_phase = "READY"

        self.agv_pos = np.array([P.AGV_DOCK_XY[0], P.AGV_DOCK_XY[1], P.FACTORY_FLOOR_Z], dtype=float)
        self.agv_yaw = 0.0
        self.agv_phase = "DOCK_IDLE"
        self.agv_waypoints = deque()
        self.agv_active_mission = ""         # "" | "PICK_SQ" | "PICK_CYL"
        self.agv_task_queue = deque()
        self.agv_cargo = None                # None | {"kind": "square"|"round", "items_rel": [(kind, welded, weld_ok, rel_xyz), ...]}
        self.agv_status = "Đang chờ lệnh tại Trạm Sạc"
        self.warehouse_cartons = []          # Danh sách các thùng thành phẩm đã nhập lên Kệ Kho 2 tầng

        self.items = []
        self._next_uid = 1
        self.r1_queue = deque()
        self.r2_queue = deque()
        self.r3_queue = deque()
        self.r1_held_item = None
        self.r3_held_item = None
        self.gantry_held_item = None
        self.welding_item = None
        self.sorting_item = None

        self.job_name_r1 = "R1_GAP_SP"
        self.job_lines_r1 = []
        self.job_line_idx_r1 = 0
        self.job_name_r2 = "R2_HAN_AUTO"
        self.job_lines_r2 = []
        self.job_line_idx_r2 = 0
        self.job_name_r3 = "R3_PHANLOAI"
        self.job_lines_r3 = []
        self.job_line_idx_r3 = 0

        self.p_vars_r1 = {}
        self.p_vars_r2 = {}
        self.p_vars_r3 = {}
        self.stack_b_count = 0
        self.stack_c_count = 0

        self.reset_scene()
        self._publish_snapshot()

    # --------------------------------------------------------------------------
    # THUỘC TÍNH TƯƠNG THÍCH TRẠNG THÁI YRC & TRỤC NGOÀI MP3300
    # --------------------------------------------------------------------------
    @property
    def pendant_mode(self) -> str:
        return self.yrc.pendant_mode

    @pendant_mode.setter
    def pendant_mode(self, val: str):
        self.yrc.pendant_mode = str(val)

    @property
    def estop_active(self) -> bool:
        return self.yrc.estop_active

    @estop_active.setter
    def estop_active(self, val: bool):
        self.yrc.estop_active = bool(val)

    @property
    def servo_on(self) -> bool:
        return self.yrc.servo_on

    @servo_on.setter
    def servo_on(self, val: bool):
        self.yrc.servo_on = bool(val)

    @property
    def enable_locked(self) -> bool:
        return self.yrc.enable_locked

    @enable_locked.setter
    def enable_locked(self, val: bool):
        self.yrc.enable_locked = bool(val)

    @property
    def coord_mode(self) -> str:
        return self.yrc.coord_mode

    @coord_mode.setter
    def coord_mode(self, val: str):
        self.yrc.coord_mode = str(val)

    @property
    def manual_speed(self) -> str:
        return self.yrc.manual_speed

    @manual_speed.setter
    def manual_speed(self, val: str):
        self.yrc.manual_speed = str(val)

    @property
    def turntable_deg(self) -> float:
        return self.mc.axis["A1"].phys

    @turntable_deg.setter
    def turntable_deg(self, val: float):
        self.mc.axis["A1"].phys = float(val)

    @property
    def b1_mm(self) -> float:
        return self.mc.axis["B1"].phys

    @b1_mm.setter
    def b1_mm(self, val: float):
        self.mc.axis["B1"].move_clamped(val)

    @property
    def c1_mm(self) -> float:
        return self.mc.axis["C1"].phys

    @c1_mm.setter
    def c1_mm(self, val: float):
        self.mc.axis["C1"].move_clamped(val)

    def set_servo(self, on: bool):
        if not self.estop_active:
            self.servo_on = bool(on)

    def reset_alarm(self):
        self.contact_msg = ""
        self.contact_pt_3d = None
        self.yrc.reset_alarm()
        for ax in self.mc.axis.values():
            ax.clear_alarm()

    def set_ng_rate_mode(self, mode_str: str):
        if mode_str in self.NG_RATE_MODES:
            self.ng_rate_mode = mode_str

    def trigger_next_weld_ng(self):
        self.force_next_ng_flag = True

    def _decide_weld_quality_ok(self) -> bool:
        self._weld_seq_counter += 1
        if self.force_next_ng_flag:
            self.force_next_ng_flag = False
            return False
        if self.ng_rate_mode.startswith("0%"):
            return True
        if self.ng_rate_mode.startswith("Tự động"):
            return (self._weld_seq_counter % 3) != 0
        if self.ng_rate_mode.startswith("25%"):
            return (self._weld_seq_counter % 4) != 0
        if self.ng_rate_mode.startswith("50%"):
            return (self._weld_seq_counter % 2) != 0
        return True

    def _get_robot_by_idx(self, robot_idx: int) -> MotoMini6DOF:
        if robot_idx == 0:
            return self.r1
        if robot_idx == 1:
            return self.r2
        return self.r3

    def _get_q_by_idx(self, robot_idx: int) -> np.ndarray:
        if robot_idx == 0:
            return self.q1
        if robot_idx == 1:
            return self.q2
        return self.q3

    def _set_q_by_idx(self, robot_idx: int, q_val: np.ndarray):
        if robot_idx == 0:
            self.q1 = q_val
        elif robot_idx == 1:
            self.q2 = q_val
        else:
            self.q3 = q_val

    def _get_queue_by_idx(self, robot_idx: int) -> deque:
        if robot_idx == 0:
            return self.r1_queue
        if robot_idx == 1:
            return self.r2_queue
        return self.r3_queue

    def _is_welding_pack_mode(self) -> bool:
        return self.mode_idx == 0

    def _is_gantry_lid_assembly_mode(self) -> bool:
        return self.mode_idx == 0

    # --------------------------------------------------------------------------
    # QUẢN LÝ LUỒNG NỀN & SNAPSHOT NGUYÊN TỬ
    # --------------------------------------------------------------------------
    def start_background_loop(self):
        if self.alive:
            return
        self.alive = True
        if self.hse is not None:
            self.hse.start()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop_background_loop(self):
        self.alive = False
        if self.hse is not None:
            self.hse.stop()
        if self.thread is not None:
            self.thread.join(timeout=1.5)
            self.thread = None

    def post(self, fn, *args, **kwargs):
        self.cmd_q.put((fn, args, kwargs))

    def get_snapshot(self):
        with self._snap_lock:
            return self._latest_snap

    def _loop(self):
        next_t = time.perf_counter()
        while self.alive:
            while True:
                try:
                    fn, args, kwargs = self.cmd_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn(*args, **kwargs)
                except Exception as exc:
                    print("[Station cmd err]:", exc)

            self.step(DT)
            self._publish_snapshot()

            next_t += DT
            rem = next_t - time.perf_counter()
            if rem > 0.001:
                time.sleep(rem)
            else:
                next_t = time.perf_counter()

    def _publish_snapshot(self):
        items_snap = []
        sq_in_box = 0
        cyl_in_box = 0
        for it in self.items:
            if it.state == "packed_sq":
                sq_in_box += 1
            elif it.state == "packed_cyl":
                cyl_in_box += 1
            items_snap.append({
                "pos": it.pos.copy(),
                "yaw": it.yaw_deg,
                "R_override": None if it.R_override is None else it.R_override.copy(),
                "kind": it.kind,
                "has_lid": it.has_lid,
                "state": it.state,
                "size": it.size,
                "welded": it.welded,
                "weld_ok": it.weld_ok,
                "inspected_shape": it.inspected_shape,
                "inspected_quality": it.inspected_quality,
                "seam_world": (np.asarray(it.weld_seam_local) + it.pos) if len(it.weld_seam_local) >= 2 else None,
            })

        agv_cargo_snap = None
        if self.agv_cargo is not None:
            agv_cargo_snap = {
                "kind": self.agv_cargo["kind"],
                "items_rel": list(self.agv_cargo["items_rel"]),
            }

        snap = {
            "mode_idx": self.mode_idx,
            "sim_running": self.sim_running,
            "sim_time": self.sim_time,
            "completed_count": self.completed_count,
            "packed_sq_in_box": sq_in_box,
            "packed_cyl_in_box": cyl_in_box,
            "packed_sq_total": self.packed_sq_total,
            "packed_cyl_total": self.packed_cyl_total,
            "rejected_ng_total": self.rejected_ng_total,
            "shipped_sq_cartons": self.shipped_sq_cartons,
            "shipped_cyl_cartons": self.shipped_cyl_cartons,
            "agv_delivered_count": self.agv_delivered_count,
            "sq_carton_dx": self.sq_carton_dx,
            "sq_carton_vis": (self.sq_carton_phase != "WAIT_AGV_LOADED"),
            "cyl_carton_dx": self.cyl_carton_dx,
            "cyl_carton_vis": (self.cyl_carton_phase != "WAIT_AGV_LOADED"),
            "gantry_carrying_lid_kind": self.gantry_carrying_lid_kind,
            "agv_pos": self.agv_pos.copy(),
            "agv_yaw": self.agv_yaw,
            "agv_phase": self.agv_phase,
            "agv_status": self.agv_status,
            "agv_cargo": agv_cargo_snap,
            "warehouse_cartons": [(ck, cp.copy()) for ck, cp in self.warehouse_cartons],
            "vision_status": self.vision_status,
            "pendant_mode": self.pendant_mode,
            "estop": self.estop_active,
            "servo_on": self.servo_on,
            "coord_mode": self.coord_mode,
            "manual_speed": self.manual_speed,
            "contact_msg": self.contact_msg,
            "contact_pt_3d": None if self.contact_pt_3d is None else self.contact_pt_3d.copy(),
            "q1": self.q1.copy(),
            "q2": self.q2.copy(),
            "q3": self.q3.copy(),
            "r_in": list(self.r_in),
            "r_out": list(self.r_out),
            "cp_in": list(self.cp_in),
            "cp_out": list(self.cp_out),
            "io_in": list(self.io_in),
            "io_out": list(self.io_out),
            "sensors": dict(self.sensors),
            "conv_running": self.conv_running,
            "turntable_deg": self.turntable_deg,
            "b1_mm": self.b1_mm,
            "c1_mm": self.c1_mm,
            "mag2_on": self.mag2_on,
            "job_name_r1": self.job_name_r1,
            "job_lines_r1": list(self.job_lines_r1),
            "job_line_idx_r1": self.job_line_idx_r1,
            "job_name_r2": self.job_name_r2,
            "job_lines_r2": list(self.job_lines_r2),
            "job_line_idx_r2": self.job_line_idx_r2,
            "job_name_r3": self.job_name_r3,
            "job_lines_r3": list(self.job_lines_r3),
            "job_line_idx_r3": self.job_line_idx_r3,
            "p_vars_r1": {k: v.copy() for k, v in self.p_vars_r1.items()},
            "p_vars_r2": {k: v.copy() for k, v in self.p_vars_r2.items()},
            "p_vars_r3": {k: v.copy() for k, v in self.p_vars_r3.items()},
            "trail_r1": np.asarray(self.trail_r1, dtype=np.float32) if len(self.trail_r1) >= 2 else None,
            "trail_r2": np.asarray(self.trail_r2, dtype=np.float32) if len(self.trail_r2) >= 2 else None,
            "trail_r3": np.asarray(self.trail_r3, dtype=np.float32) if len(self.trail_r3) >= 2 else None,
            "planned_r1": np.asarray(self.planned_r1, dtype=np.float32) if len(self.planned_r1) >= 2 else None,
            "planned_r2": np.asarray(self.planned_r2, dtype=np.float32) if len(self.planned_r2) >= 2 else None,
            "planned_r3": np.asarray(self.planned_r3, dtype=np.float32) if len(self.planned_r3) >= 2 else None,
            "target_pt_r1": None if self.target_pt_r1 is None else self.target_pt_r1.copy(),
            "target_pt_r2": None if self.target_pt_r2 is None else self.target_pt_r2.copy(),
            "target_pt_r3": None if self.target_pt_r3 is None else self.target_pt_r3.copy(),
            "items": items_snap,
        }
        with self._snap_lock:
            self._latest_snap = snap

    # --------------------------------------------------------------------------
    # BẢO VỆ GIỚI HẠN CHẠM ĐIỂM 3D (_guard_robot_step & _guard_gantry_step)
    # --------------------------------------------------------------------------
    def _r1_tool_type(self) -> str:
        return "gripper" if self._is_welding_pack_mode() else "magnet"

    def _eval_robot_pen(self, robot_idx: int, q_test: np.ndarray):
        r1_tool = self._r1_tool_type()
        all_robs = [
            (self.r1, self.q1, r1_tool, self.r1_held_item),
            (self.r2, self.q2, "welder", None),
            (self.r3, self.q3, "gripper", self.r3_held_item),
        ]
        rob_me, _, tool_me, held_me = all_robs[robot_idx]
        others = [(r_o, q_o, t_o) for idx_o, (r_o, q_o, t_o, _) in enumerate(all_robs) if idx_o != robot_idx]
        return check_robot_collision(
            robot_idx, rob_me, q_test, tool_me,
            others, self.b1_mm, self.c1_mm, self.items,
            held_item=held_me,
            sq_carton_dx=self.sq_carton_dx,
            cyl_carton_dx=self.cyl_carton_dx,
        )

    def _guard_robot_step(self, robot_idx: int, q_prev: np.ndarray, q_candidate: np.ndarray, stop_queue_on_hit: bool = False) -> np.ndarray:
        rob = self._get_robot_by_idx(robot_idx)
        q_cand = rob.clamp_joints(q_candidate)
        pen, part_name, obs_name, hit_pt = self._eval_robot_pen(robot_idx, q_cand)
        if pen <= TOL_MM:
            if self.contact_msg.startswith(f"R{robot_idx + 1}:"):
                self.contact_msg = ""
                self.contact_pt_3d = None
            return q_cand

        pen0, _, _, _ = self._eval_robot_pen(robot_idx, q_prev)
        if pen0 > TOL_MM and pen < pen0 - 1e-3:
            return q_cand

        lo, hi = 0.0, 1.0
        if pen0 <= TOL_MM:
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                q_mid = q_prev + mid * (q_cand - q_prev)
                if self._eval_robot_pen(robot_idx, q_mid)[0] <= TOL_MM:
                    lo = mid
                else:
                    hi = mid
        q_safe = q_prev + lo * (q_cand - q_prev)

        r_label = f"R{robot_idx + 1}"
        self.contact_msg = f"{r_label}: {part_name} chạm [{obs_name}] — Đã chặn tại giới hạn!"
        self.contact_pt_3d = hit_pt
        self.collision_count += 1
        self.yrc.raise_alarm(self.contact_msg)

        if stop_queue_on_hit:
            self._get_queue_by_idx(robot_idx).clear()
            self.sim_running = False
        return q_safe

    def _guard_gantry_step(self, prev_b1: float, prev_c1: float) -> bool:
        if self.b1_mm == prev_b1 and self.c1_mm == prev_c1:
            return True
        r1_tool = self._r1_tool_type()
        robs_all = [(self.r1, self.q1, r1_tool), (self.r2, self.q2, "welder"), (self.r3, self.q3, "gripper")]
        pen, part_name, obs_name, hit_pt = check_gantry_collision(
            self.b1_mm, self.c1_mm, robs_all, self.items, gantry_held_item=self.gantry_held_item
        )
        if pen <= TOL_MM:
            if self.contact_msg.startswith("Gantry:"):
                self.contact_msg = ""
                self.contact_pt_3d = None
            return True

        pen0 = check_gantry_collision(
            prev_b1, prev_c1, robs_all, self.items, gantry_held_item=self.gantry_held_item
        )[0]
        if pen0 > TOL_MM and pen < pen0 - 1e-3:
            return True

        self.mc.axis["B1"].phys = prev_b1
        self.mc.axis["C1"].phys = prev_c1
        msg = f"Gantry: {part_name} chạm [{obs_name}] — Đã dừng trục!"
        self.mc.axis["C1"].set_alarm(ALM_CRASH, msg)
        self.contact_msg = msg
        self.contact_pt_3d = hit_pt
        self.collision_count += 1
        return False

    # --------------------------------------------------------------------------
    # CÀI ĐẶT CẢNH, CẤP PHÔI HỖN HỢP & GỌI XE TỰ HÀNH AGV
    # --------------------------------------------------------------------------
    def set_logic_mode(self, idx: int):
        self.mode_idx = int(idx) % len(self.LOGIC_MODES)
        self.reset_scene()

    def clear_trails(self):
        self.trail_r1.clear()
        self.trail_r2.clear()
        self.trail_r3.clear()

    def clear_all_items(self):
        self.items.clear()
        self.r1_held_item = None
        self.r3_held_item = None
        self.gantry_held_item = None
        self.gantry_carrying_lid_kind = ""
        self.welding_item = None
        self.sorting_item = None
        self.stack_b_count = 0
        self.stack_c_count = 0

    def _choose_slot_kind_and_size(self, slot_name: str, forced_kind: str = None):
        if forced_kind == "box_lid":
            return "box_lid", (44.0, 58.0, 34.0)
        if forced_kind == "cyl_lid":
            return "cyl_lid", (39.0, 39.0, 41.0)

        if self.mode_idx == 0:
            even_batch = (self._refill_batch_idx % 2 == 0)
            if slot_name == "A1":
                is_cyl = not even_batch
            elif slot_name == "A2":
                is_cyl = even_batch
            else:
                is_cyl = not even_batch
            return ("cyl_lid", (39.0, 39.0, 41.0)) if is_cyl else ("box_lid", (44.0, 58.0, 34.0))
        
        kind = "vn_flag" if slot_name in ("A1", "A3") else "jp_flag"
        return kind, (38.0, 50.0, 14.0)

    def spawn_at_slot(self, slot_name: str, forced_kind: str = None):
        if slot_name not in self.PALETTE_SLOTS:
            return
        self.items = [it for it in self.items if not (it.state == "palette" and it.slot_name == slot_name)]
        base_xyz, yaw = self.PALETTE_SLOTS[slot_name]
        kind, sz = self._choose_slot_kind_and_size(slot_name, forced_kind=forced_kind)
        # Ở Mode 0 (Nhà máy khép kín), phôi trên Palette là THÂN MỞ CHƯA ĐẬY NẮP (has_lid=False) để Gantry lắp nắp!
        start_with_lid = (not self._is_gantry_lid_assembly_mode())
        pos = np.array([base_xyz[0], base_xyz[1], base_xyz[2] + sz[2] * 0.5])
        it = WorkpieceItem(self._next_uid, pos, yaw_deg=yaw, kind=kind, size=sz, has_lid=start_with_lid)
        self._next_uid += 1
        it.state = "palette"
        it.slot_name = slot_name
        self.items.append(it)

    def spawn_mixed_batch_palette(self):
        self._refill_batch_idx += 1
        for sl in ("A1", "A2", "A3"):
            self.spawn_at_slot(sl)
        self._evaluate_all_sensors()

    def spawn_on_conveyor(self, forced_kind: str = None):
        if forced_kind == "box_lid":
            kind, sz = "box_lid", (44.0, 58.0, 34.0)
        elif forced_kind == "cyl_lid":
            kind, sz = "cyl_lid", (39.0, 39.0, 41.0)
        elif self.mode_idx in (1, 2):
            kind, sz = "vn_flag", (38.0, 50.0, 14.0)
        else:
            kind, sz = "box_lid", (44.0, 58.0, 34.0)

        y_sp = P.GANTRY_Y if self.mode_idx == 2 else self.Y_DROP
        for ex in self.items:
            if ex.state == "conveyor" and abs(ex.pos[1] - y_sp) < 52.0:
                return
        pos = np.array([P.CONV_X, y_sp, sz[2] * 0.5])
        it = WorkpieceItem(self._next_uid, pos, yaw_deg=0.0, kind=kind, size=sz, has_lid=True)
        self._next_uid += 1
        it.state = "conveyor"
        self.items.append(it)
        if self._is_welding_pack_mode() and not self.sensor_weld_busy() and not self.sensor_exit_busy():
            self.conv_dir = 1.0
            self.conv_running = True

    def dispatch_cartons_now(self):
        """Xuất ngay các thùng đang có sản phẩm ra đầu dàn con lăn và gọi Xe tự hành AGV tới chở về Kệ Kho!"""
        if self.r3_queue:
            return
        if self.sq_carton_phase == "READY" and any(it.state == "packed_sq" for it in self.items):
            self.sq_carton_phase = "DISPATCH_OUT"
        if self.cyl_carton_phase == "READY" and any(it.state == "packed_cyl" for it in self.items):
            self.cyl_carton_phase = "DISPATCH_OUT"

    def sensor_weld_busy(self) -> bool:
        return bool(self.r2_queue) or any(
            it.state == "conveyor" and (not it.welded) and abs(it.pos[1] - self.Y_WELD) < 16.0
            for it in self.items
        )

    def sensor_exit_busy(self) -> bool:
        return any(
            it.state == "conveyor" and it.welded and abs(it.pos[1] - self.Y_EXIT) < 16.0
            for it in self.items
        )

    def reset_scene(self):
        self.sim_time = 0.0
        self.completed_count = 0
        self.packed_sq_total = 0
        self.packed_cyl_total = 0
        self.rejected_ng_total = 0
        self.shipped_sq_cartons = 0
        self.shipped_cyl_cartons = 0
        self.agv_delivered_count = 0
        self._refill_batch_idx = 0
        self._weld_seq_counter = 0
        self.force_next_ng_flag = False
        self.collision_count = 0
        self.active_jog = None
        self.active_gantry_jog = None
        self.reset_alarm()

        self.q1 = np.zeros(6, dtype=float)
        self.q2 = np.zeros(6, dtype=float)
        self.q3 = P.R3_HOME_Q.copy()
        self.r1_queue.clear()
        self.r2_queue.clear()
        self.r3_queue.clear()
        self.clear_trails()
        self.planned_r1 = []
        self.planned_r2 = []
        self.planned_r3 = []
        self.target_pt_r1 = None
        self.target_pt_r2 = None
        self.target_pt_r3 = None

        self.sq_carton_dx = 0.0
        self.sq_carton_phase = "READY"
        self.cyl_carton_dx = 0.0
        self.cyl_carton_phase = "READY"

        self.agv_pos = np.array([P.AGV_DOCK_XY[0], P.AGV_DOCK_XY[1], P.FACTORY_FLOOR_Z], dtype=float)
        self.agv_yaw = 0.0
        self.agv_phase = "DOCK_IDLE"
        self.agv_waypoints.clear()
        self.agv_active_mission = ""
        self.agv_task_queue.clear()
        self.agv_cargo = None
        self.agv_status = "Đang chờ lệnh tại Trạm Sạc"
        self.warehouse_cartons.clear()

        self.r_in = [False] * 10
        self.r_out = [False] * 10
        self.cp_out = [False] * 8
        self.io_out = [False] * 8
        self.pulse_timers.clear()
        self.vision_status = "Chờ SP sau viền mí tại Camera AI..."

        self.mc.reset_axes(b1_init=P.GANTRY_PARK_B1)
        self.turntable_target_deg = 0.0
        self.mag2_on = False
        self.gantry_phase = "IDLE"
        self.gantry_carrying_lid_kind = ""

        self.clear_all_items()
        (
            self.p_vars_r1, self.p_vars_r2, self.p_vars_r3,
            self.job_name_r1, self.job_lines_r1,
            self.job_name_r2, self.job_lines_r2,
            self.job_name_r3, self.job_lines_r3,
        ) = build_mode_jobs(self.mode_idx)

        if self._is_welding_pack_mode():
            self.r1.tool_length = 50.0
            self.r3.tool_length = 50.0
            self.conv_dir = 1.0
            self.conv_running = False
            for sl in ("A1", "A2", "A3"):
                self.spawn_at_slot(sl)
        elif self.mode_idx == 1:
            self.r1.tool_length = 42.0
            self.conv_dir = 1.0
            self.conv_running = False
            for sl in ("A1", "A2", "A3"):
                self.spawn_at_slot(sl)
            self.cp_in[4] = True
            self.cp_in[5] = True
            self.cp_in[6] = True
        else:
            self.r1.tool_length = 42.0
            self.conv_dir = -1.0
            self.conv_running = True
            self.spawn_on_conveyor()

        self._evaluate_all_sensors()
        self.job_line_idx_r1 = 2
        self.job_line_idx_r2 = 2
        self.job_line_idx_r3 = 2

    # --------------------------------------------------------------------------
    # JOG TAY CÓ BẢO VỆ GIỚI HẠN CHẠM ĐIỂM CHO CẢ 3 ROBOT & TRỤC NGOÀI
    # --------------------------------------------------------------------------
    def set_jog_state(self, robot_idx: int, axis_idx: int, direction: int, high_speed: bool = False):
        if direction == 0:
            self.active_jog = None
            return
        if self.estop_active:
            return
        self.pendant_mode = "TEACH"
        self.sim_running = False
        self.servo_on = True
        if self.manual_speed == "INCH":
            self._apply_jog_step(robot_idx, axis_idx, direction, high_speed, dt_scale=1.0)
            self.active_jog = None
        else:
            self.active_jog = (robot_idx, axis_idx, direction, high_speed)

    def _apply_jog_step(self, robot_idx: int, axis_idx: int, direction: int, high_speed: bool, dt_scale: float = 0.45):
        if self.estop_active or not self.servo_on or not self.enable_locked:
            return
        rob = self._get_robot_by_idx(robot_idx)
        q_cur = self._get_q_by_idx(robot_idx).copy()
        q_cand = rob.jog_step(q_cur, self.coord_mode, axis_idx, direction * dt_scale,
                              self.manual_speed, high_speed=high_speed)
        q_safe = self._guard_robot_step(robot_idx, q_cur, q_cand, stop_queue_on_hit=False)
        self._set_q_by_idx(robot_idx, q_safe)

        T_tcp = rob.forward_kinematics(q_safe, in_world=True)[-1]
        if robot_idx == 0:
            self.trail_r1.append(T_tcp[:3, 3].copy())
            if self.r1_held_item is not None:
                offset_z = self.r1_held_item.size[2] * (0.18 if self._is_welding_pack_mode() else 0.5)
                self.r1_held_item.pos = T_tcp[:3, 3] + T_tcp[:3, 2] * offset_z
                self.r1_held_item.R_override = T_tcp[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        elif robot_idx == 1:
            self.trail_r2.append(T_tcp[:3, 3].copy())
        else:
            self.trail_r3.append(T_tcp[:3, 3].copy())
            if self.r3_held_item is not None:
                offset_z = self.r3_held_item.size[2] * 0.24
                self.r3_held_item.pos = T_tcp[:3, 3] + T_tcp[:3, 2] * offset_z
                self.r3_held_item.R_override = T_tcp[:3, :3] @ np.diag([1.0, -1.0, -1.0])

    def jog_external_axis(self, axis_name: str, delta: float):
        if self.estop_active or not self.servo_on:
            return
        prev_b1, prev_c1 = self.b1_mm, self.c1_mm
        if axis_name == "A1":
            self.turntable_deg = self.turntable_deg + float(delta)
            self.turntable_target_deg = self.turntable_deg
        elif axis_name == "B1":
            self.b1_mm = self.b1_mm + float(delta)
        elif axis_name == "C1":
            self.c1_mm = self.c1_mm + float(delta)
        self._guard_gantry_step(prev_b1, prev_c1)

    def move_robot_to_cartesian_cmd(self, robot_idx: int, xyz_rpy_base, move_type: str = "MOVJ"):
        if self.estop_active or not self.servo_on:
            return
        self.pendant_mode = "REMOTE"
        self.sim_running = True
        rob = self._get_robot_by_idx(robot_idx)
        q_cur = self._get_q_by_idx(robot_idx)
        q_queue = self._get_queue_by_idx(robot_idx)
        q_queue.clear()

        T_cur = rob.forward_kinematics(q_cur, in_world=False)[-1]
        if move_type == "MOVI":
            p_goal = T_cur[:3, 3] + np.asarray(xyz_rpy_base[:3], dtype=float)
            R_goal = rpy_deg_to_rotation(*xyz_rpy_base[3:]) @ T_cur[:3, :3]
        else:
            p_goal = np.asarray(xyz_rpy_base[:3], dtype=float)
            R_goal = rpy_deg_to_rotation(*xyz_rpy_base[3:])

        if move_type == "MOVJ":
            q_goal = rob.inverse_kinematics(p_goal, R_goal, q_cur, in_world=False)
            qs = interpolate_movj(q_cur, q_goal, 30)
        else:
            qs = interpolate_movl(rob, T_cur[:3, 3], T_cur[:3, :3], p_goal, R_goal, q_cur, 30, in_world=False)
        for q in qs:
            q_queue.append({"q": q, "line": 3})

    def go_home_robot(self, robot_idx: int):
        if self.estop_active or not self.servo_on:
            return
        self.reset_alarm()
        q_cur = self._get_q_by_idx(robot_idx)
        q_queue = self._get_queue_by_idx(robot_idx)
        q_queue.clear()
        self.sim_running = True
        if self.pendant_mode == "TEACH":
            self.pendant_mode = "PLAY"
        q_home_tgt = P.R3_HOME_Q.copy() if robot_idx == 2 else np.zeros(6)
        for q in interpolate_movj(q_cur, q_home_tgt, 26):
            q_queue.append({"q": q, "line": 3})

    def trigger_pulse(self, group: str, idx: int, duration_sec: float):
        self.pulse_timers[(group, idx)] = float(duration_sec)
        if group == "cp" and 0 <= idx < 8:
            self.cp_out[idx] = True
        elif group == "io" and 0 <= idx < 8:
            self.io_out[idx] = True
        elif group == "rout" and 1 <= idx < len(self.r_out):
            self.r_out[idx] = True

    # --------------------------------------------------------------------------
    # QUÉT CẢM BIẾN & CAMERA AI KIỂM TRA ĐỒNG THỜI CHẤT LƯỢNG (OK/NG) + HÌNH DẠNG
    # --------------------------------------------------------------------------
    def _evaluate_all_sensors(self):
        on_pal = any(it.state == "palette" and it.slot_name in ("A1", "A2", "A3") for it in self.items)
        on_conv = [it for it in self.items if it.state == "conveyor"]

        s_drop = any(abs(it.pos[1] - self.Y_DROP) < 26.0 for it in on_conv)
        s_conv = any(abs(it.pos[1] - self.Y_CONV_PICK) < 24.0 for it in on_conv)
        s_weld = any(abs(it.pos[1] - self.Y_WELD) < 26.0 for it in on_conv)

        exit_items = [it for it in on_conv if abs(it.pos[1] - self.Y_EXIT) < 24.0]
        s_exit = len(exit_items) > 0
        s_vis_sq = False
        s_vis_cyl = False
        s_vis_ng = False

        if exit_items:
            it_ex = exit_items[0]
            it_ex.inspected_shape = "SQUARE" if it_ex.kind == "box_lid" else "ROUND"
            it_ex.inspected_quality = "OK" if it_ex.weld_ok else "NG"
            if not it_ex.weld_ok:
                s_vis_ng = True
                self.vision_status = f"AI #{it_ex.uid}: ❌ LỖI VIỀN MÍ (NG) → Loại vào Thùng Phế Phẩm Đỏ!"
            elif it_ex.kind == "box_lid":
                s_vis_sq = True
                self.vision_status = f"AI #{it_ex.uid}: ✅ ĐẠT (OK) - HỘP THIẾC → Xếp Thùng Trái (#1)"
            else:
                s_vis_cyl = True
                self.vision_status = f"AI #{it_ex.uid}: ✅ ĐẠT (OK) - LON ĐỒ HỘP → Xếp Thùng Phải (#2)"
        elif self.r3_held_item is not None:
            if not self.r3_held_item.weld_ok:
                s_vis_ng = True
                self.vision_status = f"R3 đang loại bỏ Phế phẩm NG #{self.r3_held_item.uid} → Thùng Đỏ!"
            elif self.r3_held_item.kind == "box_lid":
                s_vis_sq = True
                self.vision_status = f"R3 đang xếp HỘP THIẾC OK #{self.r3_held_item.uid} → Thùng Trái"
            else:
                s_vis_cyl = True
                self.vision_status = f"R3 đang xếp LON ĐỒ HỘP OK #{self.r3_held_item.uid} → Thùng Phải"

        s_rot = any(it.state == "turntable" for it in self.items)
        s_home_a = (self.turntable_deg % 360.0) < 5.0 or (self.turntable_deg % 360.0) > 355.0
        s_part_r1 = self.r1_held_item is not None
        s_part_r3 = self.r3_held_item is not None

        self.sensors["S_PAL"] = on_pal
        self.sensors["S_IN_DROP"] = s_drop
        self.sensors["S_CONV"] = s_conv
        self.sensors["S_WELD"] = s_weld
        self.sensors["S_EXIT"] = s_exit
        self.sensors["S_VISION_SQ"] = s_vis_sq
        self.sensors["S_VISION_CYL"] = s_vis_cyl
        self.sensors["S_VISION_NG"] = s_vis_ng
        self.sensors["S_ROT_PART"] = s_rot
        self.sensors["S_HOME_A"] = s_home_a
        self.sensors["S_PART_R1"] = s_part_r1
        self.sensors["S_PART_R3"] = s_part_r3

        self.r_in[4] = s_part_r1
        self.r_in[5] = s_vis_sq
        self.r_in[6] = s_vis_cyl
        self.r_in[7] = s_vis_ng
        evaluate_interlock_lamps(self.sensors, self.io_out)

    # --------------------------------------------------------------------------
    # HOẠCH ĐỊNH QUỸ ĐẠO R1 / R2 / R3
    # --------------------------------------------------------------------------
    def _enqueue_r1_palette_to_turntable_assembly(self, item: WorkpieceItem):
        """Mode 0: R1 gắp thân hộp mở (chưa nắp) từ Palette A1–A3 đặt sang ổ trước Mâm xoay A1 (-25, +65)."""
        R_pick = make_tool_down_rotation(item.yaw_deg)
        R_place = make_tool_down_rotation(0.0)

        tt_load_xy = (P.TT_X, P.TT_Y - P.TT_NEST_R)
        z_grip = item.pos[2] + item.size[2] * 0.18
        p_pick = np.array([item.pos[0], item.pos[1], z_grip])
        p_pick_up = np.array([item.pos[0], item.pos[1], z_grip + 74.0])
        p_mid = np.array([72.0, -68.0, 136.0])
        z_tt_tcp = item.size[2] * 0.68 + 1.5
        p_tt = np.array([tt_load_xy[0], tt_load_xy[1], z_tt_tcp])
        p_tt_up = np.array([tt_load_xy[0], tt_load_xy[1], z_tt_tcp + 68.0])

        q0 = self.q1.copy()
        q_p1 = self.r1.inverse_kinematics(p_pick_up, R_pick, q0, in_world=True)
        s1 = interpolate_movj(q0, q_p1, 18)
        s2 = interpolate_movl(self.r1, p_pick_up, R_pick, p_pick, R_pick, s1[-1], 12)
        s3 = [s2[-1].copy() for _ in range(4)]
        s4 = interpolate_movl(self.r1, p_pick, R_pick, p_pick_up, R_pick, s2[-1], 12)
        q_mid = self.r1.inverse_kinematics(p_mid, R_place, s4[-1], in_world=True)
        q_tt = self.r1.inverse_kinematics(p_tt_up, R_place, q_mid, in_world=True)
        s5 = interpolate_movj(s4[-1], q_mid, 13) + interpolate_movj(q_mid, q_tt, 14)
        s6 = interpolate_movl(self.r1, p_tt_up, R_place, p_tt, R_place, s5[-1], 12)
        s7 = [s6[-1].copy() for _ in range(4)]
        s8 = interpolate_movl(self.r1, p_tt, R_place, p_tt_up, R_place, s6[-1], 12)
        s9 = interpolate_movj(s8[-1], q_mid, 12) + interpolate_movj(q_mid, np.zeros(6), 14)

        all_qs = s1 + s2 + s4 + s5 + s6
        self.planned_r1 = [self.r1.forward_kinematics(q, in_world=True)[-1][:3, 3] for q in all_qs]
        self.target_pt_r1 = p_tt.copy()

        for q in s1:
            self.r1_queue.append({"q": q, "line": 5})
        for q in s2:
            self.r1_queue.append({"q": q, "line": 6})
        for idx_s, q in enumerate(s3):
            cb = ("grab_r1", item) if idx_s == 0 else None
            self.r1_queue.append({"q": q, "line": 7 if idx_s < 2 else 8, "cb": cb})
        for q in s4:
            self.r1_queue.append({"q": q, "line": 9})
        for q in s5:
            self.r1_queue.append({"q": q, "line": 10})
        for q in s6:
            self.r1_queue.append({"q": q, "line": 12})
        for idx_s, q in enumerate(s7):
            cb = ("release_turntable", item) if idx_s == 0 else None
            self.r1_queue.append({"q": q, "line": 13, "cb": cb})
        for idx_s, q in enumerate(s8):
            cb = ("start_gantry_lid_assembly", None) if idx_s == len(s8) - 1 else None
            self.r1_queue.append({"q": q, "line": 14 if idx_s < len(s8) - 1 else 15, "cb": cb})
        for q in s9:
            self.r1_queue.append({"q": q, "line": 16})

    def _enqueue_r1_pick_to_conveyor(self, item: WorkpieceItem):
        R_pick = make_tool_down_rotation(item.yaw_deg)
        R_place = make_tool_down_rotation(0.0)

        z_grip = item.pos[2] + item.size[2] * 0.18
        p_pick = np.array([item.pos[0], item.pos[1], z_grip])
        p_pick_up = np.array([item.pos[0], item.pos[1], z_grip + 74.0])
        p_mid = np.array([145.0, -165.0, 125.0])
        p_drop = np.array([P.CONV_X, self.Y_DROP, item.size[2] * 0.68 + 1.5])
        p_drop_up = np.array([P.CONV_X, self.Y_DROP, item.size[2] * 0.68 + 75.0])

        q0 = self.q1.copy()
        q_p1 = self.r1.inverse_kinematics(p_pick_up, R_pick, q0, in_world=True)
        seg1 = interpolate_movj(q0, q_p1, 20)
        seg2 = interpolate_movl(self.r1, p_pick_up, R_pick, p_pick, R_pick, seg1[-1], 13)
        seg3 = [seg2[-1].copy() for _ in range(5)]
        seg4 = interpolate_movl(self.r1, p_pick, R_pick, p_pick_up, R_pick, seg2[-1], 13)
        q_mid = self.r1.inverse_kinematics(p_mid, R_place, seg4[-1], in_world=True)
        q_p4 = self.r1.inverse_kinematics(p_drop_up, R_place, q_mid, in_world=True)
        seg5 = interpolate_movj(seg4[-1], q_mid, 14) + interpolate_movj(q_mid, q_p4, 14)
        seg6 = interpolate_movl(self.r1, p_drop_up, R_place, p_drop, R_place, seg5[-1], 13)
        seg7 = [seg6[-1].copy() for _ in range(5)]
        seg8 = interpolate_movl(self.r1, p_drop, R_place, p_drop_up, R_place, seg6[-1], 13)
        seg9 = interpolate_movj(seg8[-1], np.zeros(6), 18)

        all_qs = seg1 + seg2 + seg4 + seg5 + seg6
        self.planned_r1 = [self.r1.forward_kinematics(q, in_world=True)[-1][:3, 3] for q in all_qs]
        self.target_pt_r1 = p_drop.copy()

        for q in seg1:
            self.r1_queue.append({"q": q, "line": 5})
        for q in seg2:
            self.r1_queue.append({"q": q, "line": 6})
        for idx_s, q in enumerate(seg3):
            cb = ("grab_r1", item) if idx_s == 0 else None
            self.r1_queue.append({"q": q, "line": 7 if idx_s < 3 else 8, "cb": cb})
        for q in seg4:
            self.r1_queue.append({"q": q, "line": 9})
        for q in seg5:
            self.r1_queue.append({"q": q, "line": 10})
        for q in seg6:
            self.r1_queue.append({"q": q, "line": 12})
        for idx_s, q in enumerate(seg7):
            cb = ("release_conveyor", item) if idx_s == 0 else None
            self.r1_queue.append({"q": q, "line": 13, "cb": cb})
        for idx_s, q in enumerate(seg8):
            cb = ("start_conveyor_if_drop_detected", None) if idx_s == len(seg8) - 1 else None
            self.r1_queue.append({"q": q, "line": 14 if idx_s < len(seg8) - 1 else 15, "cb": cb})
        for q in seg9:
            self.r1_queue.append({"q": q, "line": 16})

    def _enqueue_r2_weld_box_lid(self, item: WorkpieceItem):
        cx, cy = item.pos[0], item.pos[1]
        z_lid = item.size[2] + 1.2
        q0 = self.q2.copy()
        is_ok_weld = self._decide_weld_quality_ok()
        item.weld_ok = is_ok_weld

        if item.kind == "box_lid":
            R_weld = make_tool_down_rotation(180.0)
            hx = item.size[0] * 0.5 - 2.0
            hy = item.size[1] * 0.5 - 2.0
            c1 = np.array([cx - hx, cy - hy, z_lid])
            c2 = np.array([cx - hx, cy + hy, z_lid])
            c3 = np.array([cx + hx, cy + hy, z_lid])
            c4 = np.array([cx + hx, cy - hy, z_lid])
            c1_up = np.array([c1[0], c1[1], z_lid + 54.0])

            q_up = self.r2.inverse_kinematics(c1_up, R_weld, q0, in_world=True)
            s_app_j = interpolate_movj(q0, q_up, 20)
            s_app_l = interpolate_movl(self.r2, c1_up, R_weld, c1, R_weld, s_app_j[-1], 12)
            e1 = interpolate_movl(self.r2, c1, R_weld, c2, R_weld, s_app_l[-1], 18, constant_speed=True)
            e2 = interpolate_movl(self.r2, c2, R_weld, c3, R_weld, e1[-1], 14, constant_speed=True)
            e3 = interpolate_movl(self.r2, c3, R_weld, c4, R_weld, e2[-1], 18, constant_speed=True)
            e4 = interpolate_movl(self.r2, c4, R_weld, c1, R_weld, e3[-1], 14, constant_speed=True)
            s_ret_l = interpolate_movl(self.r2, c1, R_weld, c1_up, R_weld, e4[-1], 12)
            s_ret_j = interpolate_movj(s_ret_l[-1], np.zeros(6), 18)

            all_qs = s_app_j + s_app_l + e1 + e2 + e3 + e4
            self.planned_r2 = [self.r2.forward_kinematics(q, in_world=True)[-1][:3, 3] for q in all_qs]
            self.target_pt_r2 = c1.copy()

            for q in s_app_j:
                self.r2_queue.append({"q": q, "line": 5})
            for q in s_app_l:
                self.r2_queue.append({"q": q, "line": 6})
            for line_no, seg in ((8, e1), (9, e2), (10, e3), (11, e4)):
                for idx_w, q in enumerate(seg):
                    # Nếu phôi bị mô phỏng lỗi NG: ngắt áp lực con lăn ở cạnh thứ 3 để tạo vết hở viền mí trực quan!
                    active_w = item if (is_ok_weld or line_no != 10 or idx_w < 4) else None
                    self.r2_queue.append({"q": q, "line": line_no, "weld_item": active_w})
            for idx_s, q in enumerate(s_ret_l):
                cb = ("weld_done", item) if idx_s == 0 else None
                self.r2_queue.append({"q": q, "line": 12 if idx_s == 0 else 13, "cb": cb})
            for q in s_ret_j:
                self.r2_queue.append({"q": q, "line": 16})
        else:
            rad = item.size[0] * 0.5 - 1.5
            tilt = math.radians(22.0)

            def cyl_orient(ang_rad):
                zx = math.sin(tilt) * (-0.65 - 0.35 * math.cos(ang_rad))
                zy = math.sin(tilt) * (-0.35 * math.sin(ang_rad))
                zz = -math.cos(tilt)
                return make_tilted_weld_rotation([zx, zy, zz], x_hint=(0.0, 1.0, 0.0))

            p_start = np.array([cx + rad, cy, z_lid])
            p_up = np.array([cx + rad, cy, z_lid + 56.0])
            R0 = cyl_orient(0.0)

            q_up = self.r2.inverse_kinematics(p_up, R0, q0, in_world=True)
            s_app_j = interpolate_movj(q0, q_up, 20)
            s_app_l = interpolate_movl(self.r2, p_up, R0, p_start, R0, s_app_j[-1], 12)
            s_movc = interpolate_movc_full_circle(self.r2, (cx, cy, z_lid), rad, 0.0, cyl_orient, s_app_l[-1], 68)
            s_ret_l = interpolate_movl(self.r2, p_start, R0, p_up, R0, s_movc[-1], 12)
            s_ret_j = interpolate_movj(s_ret_l[-1], np.zeros(6), 18)

            all_qs = s_app_j + s_app_l + s_movc
            self.planned_r2 = [self.r2.forward_kinematics(q, in_world=True)[-1][:3, 3] for q in all_qs]
            self.target_pt_r2 = p_start.copy()

            for q in s_app_j:
                self.r2_queue.append({"q": q, "line": 5})
            for q in s_app_l:
                self.r2_queue.append({"q": q, "line": 6})
            n_mc = len(s_movc)
            for idx_c, q in enumerate(s_movc):
                ln = 8 if idx_c < n_mc // 3 else (9 if idx_c < 2 * n_mc // 3 else 10)
                active_w = item if (is_ok_weld or not (n_mc // 2 <= idx_c <= n_mc // 2 + 16)) else None
                self.r2_queue.append({"q": q, "line": ln, "weld_item": active_w})
            for idx_s, q in enumerate(s_ret_l):
                cb = ("weld_done", item) if idx_s == 0 else None
                self.r2_queue.append({"q": q, "line": 11 if idx_s == 0 else 12, "cb": cb})
            for q in s_ret_j:
                self.r2_queue.append({"q": q, "line": 15})

    def _enqueue_r3_sort_and_pack(self, item: WorkpieceItem):
        """
        Hoạch định quỹ đạo Robot R3:
          - Nếu `not item.weld_ok` (Camera AI báo NG) -> gắp thả sang Thùng Phế phẩm Đỏ tại (86, 402)!
          - Nếu `item.weld_ok` & `box_lid` -> xếp vào Thùng Hộp Thiếc (Trái) theo lưới 2x2.
          - Nếu `item.weld_ok` & `cyl_lid` -> xếp vào Thùng Lon Đồ Hộp (Phải) theo lưới 2x2.
        """
        R_pick = make_tool_down_rotation(0.0)
        R_place = make_tool_down_rotation(0.0)

        offset_z_r3 = item.size[2] * 0.24
        z_pick = item.pos[2] + offset_z_r3
        p_pick = np.array([item.pos[0], item.pos[1], z_pick])
        p_pick_up = np.array([item.pos[0], item.pos[1], z_pick + 74.0])

        if not item.weld_ok:
            ng_slots = [(-8.0, -6.0), (8.0, 6.0), (0.0, 0.0)]
            dx_ng, dy_ng = ng_slots[self.rejected_ng_total % len(ng_slots)]
            dest_xy = (P.REJECT_BIN_XY[0] + dx_ng, P.REJECT_BIN_XY[1] + dy_ng)
            z_dest_center = P.REJECT_BIN_FLOOR_Z + item.size[2] * 0.5
            z_place = 26.0   # Thả an toàn phía trên miệng Thùng Phế phẩm Đỏ (Z_rim = -16 mm)
            z_app_safe = 152.0
            pack_state = "rejected_ng"
            slot_idx = -1
            ln_movj, ln_movl = 10, 11
        elif item.kind == "box_lid":
            cur_in_box = len([x for x in self.items if x.state == "packed_sq"])
            slot_idx = cur_in_box % P.CARTON_CAPACITY
            dx_s, dy_s = P.CARTON_SQ_SLOTS_REL[slot_idx]
            dest_xy = (P.BOX_SQ_HOME_XY[0] + dx_s, P.BOX_SQ_HOME_XY[1] + dy_s)
            z_dest_center = P.CARTON_FLOOR_Z + item.size[2] * 0.5
            z_place = z_dest_center + offset_z_r3 + 1.0
            z_app_safe = 98.0
            pack_state = "packed_sq"
            ln_movj, ln_movl = 14, 15
        else:
            cur_in_box = len([x for x in self.items if x.state == "packed_cyl"])
            slot_idx = cur_in_box % P.CARTON_CAPACITY
            dx_s, dy_s = P.CARTON_CYL_SLOTS_REL[slot_idx]
            dest_xy = (P.BOX_CYL_HOME_XY[0] + dx_s, P.BOX_CYL_HOME_XY[1] + dy_s)
            z_dest_center = P.CARTON_FLOOR_Z + item.size[2] * 0.5
            z_place = z_dest_center + offset_z_r3 + 1.0
            z_app_safe = 98.0
            pack_state = "packed_cyl"
            ln_movj, ln_movl = 18, 19

        p_place = np.array([dest_xy[0], dest_xy[1], z_place])
        p_place_up = np.array([dest_xy[0], dest_xy[1], max(z_place + 82.0, z_app_safe)])

        q0 = self.q3.copy()
        q_pick_up = self.r3.inverse_kinematics(p_pick_up, R_pick, q0, in_world=True)
        s1 = interpolate_movj(q0, q_pick_up, 15)
        s2 = interpolate_movl(self.r3, p_pick_up, R_pick, p_pick, R_pick, s1[-1], 10)
        s3 = [s2[-1].copy() for _ in range(4)]
        s4 = interpolate_movl(self.r3, p_pick, R_pick, p_pick_up, R_pick, s2[-1], 10)
        q_place_up = self.r3.inverse_kinematics(p_place_up, R_place, s4[-1], in_world=True)
        s5 = interpolate_movj(s4[-1], q_place_up, 17)
        s6 = interpolate_movl(self.r3, p_place_up, R_place, p_place, R_place, s5[-1], 11)
        s7 = [s6[-1].copy() for _ in range(4)]
        s8 = interpolate_movl(self.r3, p_place, R_place, p_place_up, R_place, s6[-1], 10)
        s9 = interpolate_movj(s8[-1], P.R3_HOME_Q.copy(), 15)

        all_qs = s1 + s2 + s4 + s5 + s6
        self.planned_r3 = [self.r3.forward_kinematics(q, in_world=True)[-1][:3, 3] for q in all_qs]
        self.target_pt_r3 = p_place.copy()

        dest_pos_center = np.array([dest_xy[0], dest_xy[1], z_dest_center])
        for q in s1:
            self.r3_queue.append({"q": q, "line": 5})
        for q in s2:
            self.r3_queue.append({"q": q, "line": 6})
        for idx_s, q in enumerate(s3):
            cb = ("grab_r3", item) if idx_s == 0 else None
            self.r3_queue.append({"q": q, "line": 7, "cb": cb})
        for q in s4:
            self.r3_queue.append({"q": q, "line": 8})
        for q in s5:
            self.r3_queue.append({"q": q, "line": ln_movj})
        for q in s6:
            self.r3_queue.append({"q": q, "line": ln_movl})
        for idx_s, q in enumerate(s7):
            cb = ("release_carton_or_ng", (item, pack_state, slot_idx, dest_pos_center)) if idx_s == 0 else None
            self.r3_queue.append({"q": q, "line": 21, "cb": cb})
        for idx_s, q in enumerate(s8):
            cb = ("check_carton_dispatch", pack_state) if idx_s == len(s8) - 1 else None
            self.r3_queue.append({"q": q, "line": 22 if idx_s < len(s8) - 1 else 23, "cb": cb})
        for q in s9:
            self.r3_queue.append({"q": q, "line": 24})

    def _enqueue_lab1_palette_pick_place(self, item: WorkpieceItem, dest_slot: str):
        R_pick = make_tool_down_rotation(item.yaw_deg)
        dest_base, dest_yaw = self.PALETTE_SLOTS[dest_slot]
        R_place = make_tool_down_rotation(dest_yaw)

        stack_idx = self.stack_b_count if dest_slot == "B" else self.stack_c_count
        z_pick = item.pos[2] + item.size[2] * 0.5 + 0.5
        p_pick = np.array([item.pos[0], item.pos[1], z_pick])
        p_pick_up = np.array([item.pos[0], item.pos[1], z_pick + 56.0])

        z_place_center = dest_base[2] + (stack_idx + 0.5) * item.size[2]
        z_place_tcp = z_place_center + item.size[2] * 0.5 + 1.0
        p_place = np.array([dest_base[0], dest_base[1], z_place_tcp])
        p_place_up = np.array([dest_base[0], dest_base[1], z_place_tcp + 58.0])

        q0 = self.q1.copy()
        q_p1 = self.r1.inverse_kinematics(p_pick_up, R_pick, q0, in_world=True)
        s1 = interpolate_movj(q0, q_p1, 22)
        s2 = interpolate_movl(self.r1, p_pick_up, R_pick, p_pick, R_pick, s1[-1], 15)
        s3 = [s2[-1].copy() for _ in range(6)]
        s4 = interpolate_movl(self.r1, p_pick, R_pick, p_pick_up, R_pick, s2[-1], 15)
        q_p2 = self.r1.inverse_kinematics(p_place_up, R_place, s4[-1], in_world=True)
        s5 = interpolate_movj(s4[-1], q_p2, 24)
        s6 = interpolate_movl(self.r1, p_place_up, R_place, p_place, R_place, s5[-1], 15)
        s7 = [s6[-1].copy() for _ in range(6)]
        s8 = interpolate_movl(self.r1, p_place, R_place, p_place_up, R_place, s6[-1], 15)
        s9 = interpolate_movj(s8[-1], np.zeros(6), 22)

        self.planned_r1 = [self.r1.forward_kinematics(q, in_world=True)[-1][:3, 3]
                           for q in (s1 + s2 + s4 + s5 + s6)]
        self.target_pt_r1 = p_place.copy()

        place_line = 7 if dest_slot == "B" else 10
        pulse_line = 8 if dest_slot == "B" else 11
        for q in s1 + s2:
            self.r1_queue.append({"q": q, "line": 5})
        for i_s, q in enumerate(s3):
            cb = ("grab_r1", item) if i_s == 0 else None
            self.r1_queue.append({"q": q, "line": 5, "cb": cb})
        for q in s4 + s5 + s6:
            self.r1_queue.append({"q": q, "line": place_line})
        for i_s, q in enumerate(s7):
            cb = ("release_palette", (item, dest_slot, np.array([dest_base[0], dest_base[1], z_place_center]), dest_yaw)) if i_s == 0 else None
            self.r1_queue.append({"q": q, "line": pulse_line, "cb": cb})
        for q in s8 + s9:
            self.r1_queue.append({"q": q, "line": 13})

    def _enqueue_lab3_conveyor_to_turntable(self, item: WorkpieceItem):
        R_pick = make_tool_down_rotation(item.yaw_deg)
        R_place = make_tool_down_rotation(0.0)

        tt_load_xy = (P.TT_X, P.TT_Y - P.TT_NEST_R)
        z_pick = item.pos[2] + item.size[2] * 0.5 + 0.5
        p_pick = np.array([item.pos[0], item.pos[1], z_pick])
        p_pick_up = np.array([item.pos[0], item.pos[1], z_pick + 58.0])
        p_mid = np.array([105.0, 0.0, 125.0])
        p_tt = np.array([tt_load_xy[0], tt_load_xy[1], item.size[2] + 1.0])
        p_tt_up = np.array([tt_load_xy[0], tt_load_xy[1], item.size[2] + 62.0])

        q0 = self.q1.copy()
        q1 = self.r1.inverse_kinematics(p_pick_up, R_pick, q0, in_world=True)
        s1 = interpolate_movj(q0, q1, 20)
        s2 = interpolate_movl(self.r1, p_pick_up, R_pick, p_pick, R_pick, s1[-1], 14)
        s3 = [s2[-1].copy() for _ in range(7)]
        s4 = interpolate_movl(self.r1, p_pick, R_pick, p_pick_up, R_pick, s2[-1], 14)
        q_mid = self.r1.inverse_kinematics(p_mid, R_place, s4[-1], in_world=True)
        q4 = self.r1.inverse_kinematics(p_tt_up, R_place, q_mid, in_world=True)
        s5 = interpolate_movj(s4[-1], q_mid, 16) + interpolate_movj(q_mid, q4, 16)
        s6 = interpolate_movl(self.r1, p_tt_up, R_place, p_tt, R_place, s5[-1], 14)
        s7 = [s6[-1].copy() for _ in range(5)]
        s8 = interpolate_movl(self.r1, p_tt, R_place, p_tt_up, R_place, s6[-1], 14)
        s9 = interpolate_movj(s8[-1], np.zeros(6), 20)

        self.planned_r1 = [self.r1.forward_kinematics(q, in_world=True)[-1][:3, 3]
                           for q in (s1 + s2 + s4 + s5 + s6)]
        self.target_pt_r1 = p_tt.copy()

        for q in s1:
            self.r1_queue.append({"q": q, "line": 6})
        for q in s2:
            self.r1_queue.append({"q": q, "line": 7})
        for i_s, q in enumerate(s3):
            cb = ("grab_r1", item) if i_s == 0 else None
            self.r1_queue.append({"q": q, "line": 8 if i_s < 3 else 9, "cb": cb})
        for q in s4:
            self.r1_queue.append({"q": q, "line": 10})
        for q in s5:
            self.r1_queue.append({"q": q, "line": 12})
        for q in s6:
            self.r1_queue.append({"q": q, "line": 13})
        for i_s, q in enumerate(s7):
            cb = ("release_turntable", item) if i_s == 0 else None
            self.r1_queue.append({"q": q, "line": 14, "cb": cb})
        for i_s, q in enumerate(s8):
            cb = ("pulse_ot3_turntable", None) if i_s == len(s8) - 1 else None
            self.r1_queue.append({"q": q, "line": 15 if i_s < len(s8) - 1 else 16, "cb": cb})
        for q in s9:
            self.r1_queue.append({"q": q, "line": 3})

    # --------------------------------------------------------------------------
    # CHU KỲ MÔ PHỎNG VẬT LÝ, GANTRY LẮP NẮP & XE TỰ HÀNH AGV
    # --------------------------------------------------------------------------
    def step(self, dt: float = DT):
        if self.estop_active:
            self.servo_on = False
            self.conv_running = False
            self.active_jog = None
            return

        if self.active_jog is not None and self.pendant_mode == "TEACH":
            r_idx, ax_idx, dir_v, hi_spd = self.active_jog
            self._apply_jog_step(r_idx, ax_idx, dir_v, hi_spd, dt_scale=0.55)

        expired = []
        for k, rem in self.pulse_timers.items():
            rem_new = rem - dt * self.speed_mult
            if rem_new <= 0.0:
                expired.append(k)
            else:
                self.pulse_timers[k] = rem_new
        for group, idx in expired:
            del self.pulse_timers[(group, idx)]
            if group == "cp" and 0 <= idx < 8:
                self.cp_out[idx] = False
            elif group == "io" and 0 <= idx < 8:
                self.io_out[idx] = False
            elif group == "rout" and 1 <= idx < len(self.r_out):
                self.r_out[idx] = False

        for idx_sw in range(4, 8):
            if self.mode_idx == 1:
                self.r_in[idx_sw + 1] = bool(self.cp_in[idx_sw])

        self._evaluate_all_sensors()

        if not self.sim_running or not self.servo_on or self.pendant_mode == "TEACH":
            return

        n_sub = max(1, int(round(self.speed_mult)))
        dt_sub = (dt * self.speed_mult) / n_sub
        for _ in range(n_sub):
            self._step_once(dt_sub)

    def step_single_instruction(self, forward: bool = True):
        if self.estop_active or not self.servo_on or not self.enable_locked:
            return
        if not self.r1_queue and not self.r2_queue and not self.r3_queue:
            self._schedule_jobs_if_ready()
        for _ in range(3):
            self._consume_robot_queues()
        self._evaluate_all_sensors()

    def _handle_callback(self, cb_tuple):
        action, payload = cb_tuple
        if action == "grab_r1":
            it = payload
            it.state = "r1_held"
            it.slot_name = ""
            self.r1_held_item = it
            self.r_out[1] = True

        elif action == "release_conveyor":
            it = payload
            it.state = "conveyor"
            it.pos = np.array([P.CONV_X, self.Y_DROP, it.size[2] * 0.5])
            it.yaw_deg = 0.0
            it.R_override = None
            self.r1_held_item = None
            self.r_out[1] = False

        elif action == "start_conveyor_if_drop_detected":
            self._evaluate_all_sensors()
            self.trigger_pulse("rout", 3, 0.25)
            if self.sensors["S_IN_DROP"] and (not self.sensor_weld_busy()) and (not self.sensor_exit_busy()):
                self.conv_dir = 1.0
                self.conv_running = True

        elif action == "start_gantry_lid_assembly":
            self.trigger_pulse("rout", 3, 0.20)
            self.io_out[0] = True
            self.turntable_target_deg = self.turntable_deg + 180.0
            self.gantry_phase = "ASM_GO_LID"

        elif action == "weld_done":
            it = payload
            it.welded = True
            self.r_out[2] = False
            self.welding_item = None
            self.trigger_pulse("rout", 4, 0.25)
            self.trigger_pulse("cp", 4, 1.0)
            if not self.sensor_exit_busy():
                self.conv_dir = 1.0
                self.conv_running = True

        elif action == "grab_r3":
            it = payload
            it.state = "r3_held"
            self.r3_held_item = it
            if self.sorting_item is it:
                self.sorting_item = None
            self.r_out[6] = True
            if any(x.state == "conveyor" for x in self.items) and (not self.sensor_weld_busy()):
                self.conv_dir = 1.0
                self.conv_running = True

        elif action == "release_carton_or_ng":
            it, pack_state, slot_idx, dest_pos_center = payload
            it.state = pack_state
            it.carton_slot = slot_idx
            it.pos = dest_pos_center.copy()
            it.yaw_deg = 0.0
            it.R_override = None
            self.r3_held_item = None
            self.r_out[6] = False
            if pack_state == "rejected_ng":
                self.rejected_ng_total += 1
                self.trigger_pulse("cp", 7, 1.2)
                ng_list = [x for x in self.items if x.state == "rejected_ng"]
                if len(ng_list) > 3:
                    self.items.remove(ng_list[0])
            else:
                self.completed_count += 1
                if pack_state == "packed_sq":
                    self.packed_sq_total += 1
                    self.trigger_pulse("cp", 5, 0.6)
                else:
                    self.packed_cyl_total += 1
                    self.trigger_pulse("cp", 6, 0.6)

        elif action == "check_carton_dispatch":
            pack_state = payload
            if pack_state == "rejected_ng":
                return
            self.trigger_pulse("rout", 7, 0.30)
            if pack_state == "packed_sq":
                n_sq = len([x for x in self.items if x.state == "packed_sq"])
                if n_sq >= P.CARTON_CAPACITY and self.sq_carton_phase == "READY":
                    self.sq_carton_phase = "DISPATCH_OUT"
                    self.vision_status = f"Thùng Hộp Thiếc đầy ({P.CARTON_CAPACITY}/{P.CARTON_CAPACITY}) → Gọi Xe AGV nhận hàng!"
            else:
                n_cyl = len([x for x in self.items if x.state == "packed_cyl"])
                if n_cyl >= P.CARTON_CAPACITY and self.cyl_carton_phase == "READY":
                    self.cyl_carton_phase = "DISPATCH_OUT"
                    self.vision_status = f"Thùng Lon Đồ Hộp đầy ({P.CARTON_CAPACITY}/{P.CARTON_CAPACITY}) → Gọi Xe AGV nhận hàng!"

        elif action == "release_palette":
            it, dest_slot, dest_pos, dest_yaw = payload
            it.state = "palette"
            it.slot_name = dest_slot
            it.pos = dest_pos
            it.yaw_deg = dest_yaw
            it.R_override = None
            self.r1_held_item = None
            self.r_out[1] = False
            if dest_slot == "B":
                self.stack_b_count += 1
                self.trigger_pulse("cp", 4, 1.0)
            else:
                self.stack_c_count += 1
                self.trigger_pulse("cp", 5, 1.0)

        elif action == "release_turntable":
            it = payload
            it.state = "turntable"
            it.pos = np.array([P.TT_X, P.TT_Y - P.TT_NEST_R, it.size[2] * 0.5])
            it.yaw_deg = 0.0
            it.R_override = None
            self.r1_held_item = None
            self.r_out[1] = False

        elif action == "pulse_ot3_turntable":
            self.trigger_pulse("rout", 3, 0.15)
            self.r_in[2] = True
            self.io_out[0] = True
            self.turntable_target_deg = self.turntable_deg + 180.0
            self.gantry_phase = "WAIT_TT_ROTATE"

    def _consume_robot_queues(self):
        is_remote = (self.pendant_mode == "REMOTE")

        if self.r1_queue:
            step1 = self.r1_queue.popleft()
            if step1.get("cb") is not None:
                self._handle_callback(step1["cb"])
            q_prev1 = self.q1.copy()
            self.q1 = self._guard_robot_step(0, q_prev1, step1["q"], stop_queue_on_hit=is_remote)
            self.job_line_idx_r1 = step1.get("line", 3)

            T_tcp1 = self.r1.forward_kinematics(self.q1, in_world=True)[-1]
            self.trail_r1.append(T_tcp1[:3, 3].copy())

            if self.r1_held_item is not None:
                offset_z = self.r1_held_item.size[2] * (0.18 if self._is_welding_pack_mode() else 0.5)
                self.r1_held_item.pos = T_tcp1[:3, 3] + T_tcp1[:3, 2] * offset_z
                self.r1_held_item.R_override = T_tcp1[:3, :3] @ np.diag([1.0, -1.0, -1.0])

        if self.r2_queue:
            step2 = self.r2_queue.popleft()
            if step2.get("cb") is not None:
                self._handle_callback(step2["cb"])
            q_prev2 = self.q2.copy()
            self.q2 = self._guard_robot_step(1, q_prev2, step2["q"], stop_queue_on_hit=is_remote)
            self.job_line_idx_r2 = step2.get("line", 3)

            T_tcp2 = self.r2.forward_kinematics(self.q2, in_world=True)[-1]
            tcp2 = T_tcp2[:3, 3].copy()
            self.trail_r2.append(tcp2)

            w_it = step2.get("weld_item")
            if w_it is not None:
                self.r_out[2] = True
                w_it.weld_seam_local.append(tcp2 - w_it.pos)

        if self.r3_queue:
            step3 = self.r3_queue.popleft()
            if step3.get("cb") is not None:
                self._handle_callback(step3["cb"])
            q_prev3 = self.q3.copy()
            self.q3 = self._guard_robot_step(2, q_prev3, step3["q"], stop_queue_on_hit=is_remote)
            self.job_line_idx_r3 = step3.get("line", 3)

            T_tcp3 = self.r3.forward_kinematics(self.q3, in_world=True)[-1]
            self.trail_r3.append(T_tcp3[:3, 3].copy())

            if self.r3_held_item is not None:
                offset_z3 = self.r3_held_item.size[2] * 0.24
                self.r3_held_item.pos = T_tcp3[:3, 3] + T_tcp3[:3, 2] * offset_z3
                self.r3_held_item.R_override = T_tcp3[:3, :3] @ np.diag([1.0, -1.0, -1.0])

    def _schedule_jobs_if_ready(self):
        if self._is_welding_pack_mode():
            if self._is_gantry_lid_assembly_mode():
                # Mode 0: R1 cấp thân mở sang Mâm xoay A1 bất cứ khi nào Mâm xoay & Gantry đang rảnh!
                tt_free = (not any(it.state in ("turntable", "gantry_held") for it in self.items)) and (self.gantry_phase == "IDLE")
                if not self.r1_queue and tt_free:
                    if not self.sensors["S_PAL"] and self.auto_refill:
                        self._refill_batch_idx += 1
                        for sl in ("A1", "A2", "A3"):
                            self.spawn_at_slot(sl)
                        self._evaluate_all_sensors()
                    self.r_in[1] = tt_free and self.sensors["S_PAL"]
                    if self.r_in[1]:
                        avail = sorted(
                            [it for it in self.items if it.state == "palette" and it.slot_name in ("A1", "A2", "A3")],
                            key=lambda x: x.slot_name
                        )
                        if avail:
                            self._enqueue_r1_palette_to_turntable_assembly(avail[0])
                else:
                    self.r_in[1] = False
            else:
                conv_items = [it for it in self.items if it.state == "conveyor"]
                conveyor_free_for_feed = (len(conv_items) == 0) and (not self.r2_queue)
                if not self.r1_queue and conveyor_free_for_feed:
                    if not self.sensors["S_PAL"] and self.auto_refill:
                        self._refill_batch_idx += 1
                        for sl in ("A1", "A2", "A3"):
                            self.spawn_at_slot(sl)
                        self._evaluate_all_sensors()
                    self.r_in[1] = conveyor_free_for_feed and self.sensors["S_PAL"]
                    if self.r_in[1]:
                        avail = sorted(
                            [it for it in self.items if it.state == "palette" and it.slot_name in ("A1", "A2", "A3")],
                            key=lambda x: x.slot_name
                        )
                        if avail:
                            self._enqueue_r1_pick_to_conveyor(avail[0])
                else:
                    self.r_in[1] = False

            # R2 tự động viền mí nắp khi hộp/lon thiếc dừng tại S_WELD
            if self.sensors["S_WELD"] and not self.r2_queue and self.welding_item is not None and not self.welding_item.welded:
                self.r_in[2] = True
                self._enqueue_r2_weld_box_lid(self.welding_item)
            elif not self.sensors["S_WELD"]:
                self.r_in[2] = False

            # R3 nhận sản phẩm tại S_EXIT: loại NG vào Thùng Đỏ hoặc xếp OK vào Thùng Vuông / Tròn
            if self.sensors["S_EXIT"] and not self.r3_queue and self.sorting_item is not None and self.sorting_item.welded:
                if not self.sorting_item.weld_ok:
                    target_ready = True
                elif self.sorting_item.kind == "box_lid":
                    target_ready = (self.sq_carton_phase == "READY")
                else:
                    target_ready = (self.cyl_carton_phase == "READY")
                if target_ready:
                    self.r_in[3] = True
                    self._enqueue_r3_sort_and_pack(self.sorting_item)
            elif not self.sensors["S_EXIT"]:
                self.r_in[3] = False

        elif self.mode_idx == 1:
            if not self.r1_queue:
                slot_map = [(4, "A1"), (5, "A2"), (6, "A3")]
                chosen = None
                for sw_idx, sl_name in slot_map:
                    if self.cp_in[sw_idx]:
                        found = [it for it in self.items if it.state == "palette" and it.slot_name == sl_name]
                        if found:
                            chosen = found[0]
                            break
                if chosen is not None:
                    dest = "C" if self.cp_in[7] else "B"
                    self._enqueue_lab1_palette_pick_place(chosen, dest)
                else:
                    self.job_line_idx_r1 = 4
                    if (not self.sensors["S_PAL"]) and any(self.cp_in[4:7]) and self.auto_refill:
                        self.clear_all_items()
                        for sl in ("A1", "A2", "A3"):
                            self.spawn_at_slot(sl)

        elif self.mode_idx == 2:
            if not self.r1_queue:
                if self.sensors["S_CONV"] and (not self.sensors["S_ROT_PART"]) and (not self.r_in[2]):
                    cand = [it for it in self.items if it.state == "conveyor" and abs(it.pos[1] - self.Y_CONV_PICK) < 16.0]
                    if cand:
                        self._enqueue_lab3_conveyor_to_turntable(cand[0])
                else:
                    self.job_line_idx_r1 = 4

    # --------------------------------------------------------------------------
    # ĐIỀU PHỐI DÀN CON LĂN XUẤT THÙNG & XE TỰ HÀNH AGV NHẬP KHO THÀNH PHẨM
    # --------------------------------------------------------------------------
    def _enqueue_agv_mission(self, mission_type: str):
        if mission_type not in self.agv_task_queue and self.agv_active_mission != mission_type:
            self.agv_task_queue.append(mission_type)

    def _move_agv_along_waypoints(self, dt_s: float, speed_mm_s: float = 430.0) -> bool:
        if not self.agv_waypoints:
            return True
        tx, ty = self.agv_waypoints[0]
        dx = tx - self.agv_pos[0]
        dy = ty - self.agv_pos[1]
        dist = math.hypot(dx, dy)
        if dist > 1.0:
            target_yaw = math.degrees(math.atan2(dy, dx))
            diff_y = (target_yaw - self.agv_yaw + 180.0) % 360.0 - 180.0
            self.agv_yaw += math.copysign(min(abs(diff_y), 360.0 * dt_s), diff_y)
        step_d = speed_mm_s * dt_s
        if dist <= step_d:
            self.agv_pos[0] = tx
            self.agv_pos[1] = ty
            self.agv_waypoints.popleft()
            return len(self.agv_waypoints) == 0
        self.agv_pos[0] += (dx / dist) * step_d
        self.agv_pos[1] += (dy / dist) * step_d
        return False

    def _update_shipping_cartons_and_agv(self, dt_s: float):
        slide_out_spd = 195.0
        slide_in_spd = 240.0

        # 1. Thùng Hộp Thiếc trượt ra mép trái bàn chờ Xe tự hành AGV tới đón
        if self.sq_carton_phase == "DISPATCH_OUT":
            step_dx = -slide_out_spd * dt_s
            self.sq_carton_dx += step_dx
            for it in self.items:
                if it.state == "packed_sq":
                    it.pos[0] += step_dx
            if self.sq_carton_dx <= -145.0:
                self.sq_carton_phase = "WAIT_AGV"
                self._enqueue_agv_mission("PICK_SQ")
        elif self.sq_carton_phase == "SLIDE_NEW_IN":
            self.sq_carton_dx = min(0.0, self.sq_carton_dx + slide_in_spd * dt_s)
            if self.sq_carton_dx >= -0.5:
                self.sq_carton_dx = 0.0
                self.sq_carton_phase = "READY"

        # 2. Thùng Lon Đồ Hộp trượt ra mép phải bàn chờ Xe tự hành AGV tới đón
        if self.cyl_carton_phase == "DISPATCH_OUT":
            step_dx = slide_out_spd * dt_s
            self.cyl_carton_dx += step_dx
            for it in self.items:
                if it.state == "packed_cyl":
                    it.pos[0] += step_dx
            if self.cyl_carton_dx >= 145.0:
                self.cyl_carton_phase = "WAIT_AGV"
                self._enqueue_agv_mission("PICK_CYL")
        elif self.cyl_carton_phase == "SLIDE_NEW_IN":
            self.cyl_carton_dx = max(0.0, self.cyl_carton_dx - slide_in_spd * dt_s)
            if self.cyl_carton_dx <= 0.5:
                self.cyl_carton_dx = 0.0
                self.cyl_carton_phase = "READY"

        # 3. Máy trạng thái điều hướng Xe tự hành AGV trên sàn nhà máy
        if self.agv_phase == "DOCK_IDLE":
            if self.agv_task_queue:
                self.agv_active_mission = self.agv_task_queue.popleft()
                if self.agv_active_mission == "PICK_SQ":
                    self.agv_waypoints = deque([
                        (P.AGV_LEFT_X, P.AGV_LANE_Y),
                        P.AGV_PICK_SQ_XY,
                    ])
                    self.agv_status = "Đang di chuyển tới đón Thùng Hộp Thiếc (Trái)"
                else:
                    self.agv_waypoints = deque([
                        (P.AGV_RIGHT_X, P.AGV_LANE_Y),
                        P.AGV_PICK_CYL_XY,
                    ])
                    self.agv_status = "Đang di chuyển tới đón Thùng Lon Đồ Hộp (Phải)"
                self.agv_phase = "TO_PICKUP"

        elif self.agv_phase == "TO_PICKUP":
            if self._move_agv_along_waypoints(dt_s):
                # Bốc thùng hàng đầy lên lưng con lăn của AGV & cấp ngay thùng rỗng mới trên bàn cho R3!
                if self.agv_active_mission == "PICK_SQ":
                    c_center_x = P.BOX_SQ_HOME_XY[0] + self.sq_carton_dx
                    c_center_y = P.BOX_SQ_HOME_XY[1]
                    rels = [
                        (it.kind, it.welded, it.pos - np.array([c_center_x, c_center_y, 0.0]))
                        for it in self.items if it.state == "packed_sq"
                    ]
                    self.items = [it for it in self.items if it.state != "packed_sq"]
                    self.shipped_sq_cartons += 1
                    self.sq_carton_dx = -115.0
                    self.sq_carton_phase = "SLIDE_NEW_IN"
                    self.agv_cargo = {"kind": "square", "items_rel": rels}
                    self.agv_waypoints = deque([P.AGV_UNLOAD_XY])
                    self.agv_status = "Đang chở Thùng Hộp Thiếc về Kệ Kho Thành Phẩm"
                else:
                    c_center_x = P.BOX_CYL_HOME_XY[0] + self.cyl_carton_dx
                    c_center_y = P.BOX_CYL_HOME_XY[1]
                    rels = [
                        (it.kind, it.welded, it.pos - np.array([c_center_x, c_center_y, 0.0]))
                        for it in self.items if it.state == "packed_cyl"
                    ]
                    self.items = [it for it in self.items if it.state != "packed_cyl"]
                    self.shipped_cyl_cartons += 1
                    self.cyl_carton_dx = 115.0
                    self.cyl_carton_phase = "SLIDE_NEW_IN"
                    self.agv_cargo = {"kind": "round", "items_rel": rels}
                    self.agv_waypoints = deque([
                        (P.AGV_RIGHT_X, P.AGV_LANE_Y),
                        (P.AGV_LEFT_X, P.AGV_LANE_Y),
                        P.AGV_UNLOAD_XY,
                    ])
                    self.agv_status = "Đang chở Thùng Lon Đồ Hộp về Kệ Kho Thành Phẩm"
                self.agv_phase = "TO_WAREHOUSE"

        elif self.agv_phase == "TO_WAREHOUSE":
            if self._move_agv_along_waypoints(dt_s):
                if self.agv_cargo is not None:
                    ck = self.agv_cargo["kind"]
                    rk_x, rk_y = P.WAREHOUSE_RACK_XY
                    y_slots = [rk_y - 140.0, rk_y, rk_y + 140.0]
                    if ck == "square":
                        n_s = sum(1 for k_ex, _ in self.warehouse_cartons if k_ex == "square")
                        pos_rk = np.array([rk_x, y_slots[n_s % 3], -176.5], dtype=float)
                    else:
                        n_r = sum(1 for k_ex, _ in self.warehouse_cartons if k_ex == "round")
                        pos_rk = np.array([rk_x, y_slots[n_r % 3], -96.5], dtype=float)
                    self.warehouse_cartons.append((ck, pos_rk))
                    if len(self.warehouse_cartons) > 6:
                        self.warehouse_cartons.pop(0)
                    self.agv_cargo = None
                    self.agv_delivered_count += 1

                if self.agv_task_queue:
                    self.agv_active_mission = self.agv_task_queue.popleft()
                    if self.agv_active_mission == "PICK_SQ":
                        self.agv_waypoints = deque([P.AGV_PICK_SQ_XY])
                        self.agv_status = "Đang di chuyển tới đón Thùng Hộp Thiếc (Trái)"
                    else:
                        self.agv_waypoints = deque([
                            (P.AGV_LEFT_X, P.AGV_LANE_Y),
                            (P.AGV_RIGHT_X, P.AGV_LANE_Y),
                            P.AGV_PICK_CYL_XY,
                        ])
                        self.agv_status = "Đang di chuyển tới đón Thùng Lon Đồ Hộp (Phải)"
                    self.agv_phase = "TO_PICKUP"
                else:
                    self.agv_active_mission = ""
                    self.agv_waypoints = deque([
                        (P.AGV_LEFT_X, P.AGV_LANE_Y),
                        P.AGV_DOCK_XY,
                    ])
                    self.agv_status = "Đã nhập kho xong → Quay về Trạm Sạc"
                    self.agv_phase = "RETURN_DOCK"

        elif self.agv_phase == "RETURN_DOCK":
            if self._move_agv_along_waypoints(dt_s):
                self.agv_yaw = 0.0
                self.agv_phase = "DOCK_IDLE"
                self.agv_status = f"Trạm Sạc (Đã nhập kho: {self.agv_delivered_count} thùng)"

    def _update_conveyor_and_peripherals(self, dt_s: float):
        self._update_shipping_cartons_and_agv(dt_s)
        conv_speed = 125.0

        for it in self.items:
            if it.state != "conveyor":
                continue

            if self._is_welding_pack_mode():
                if (not it.welded) and abs(it.pos[1] - self.Y_WELD) <= conv_speed * dt_s * 1.25:
                    it.pos[1] = self.Y_WELD
                    self.welding_item = it
                    self.conv_running = False
                elif it.welded and abs(it.pos[1] - self.Y_EXIT) <= conv_speed * dt_s * 1.25:
                    it.pos[1] = self.Y_EXIT
                    self.sorting_item = it
                    self.conv_running = False
                elif self.conv_running:
                    it.pos[1] += self.conv_dir * conv_speed * dt_s
                elif (not it.welded) and abs(it.pos[1] - self.Y_WELD) < 4.0:
                    self.welding_item = it
                elif it.welded and abs(it.pos[1] - self.Y_EXIT) < 4.0:
                    self.sorting_item = it

            elif self.mode_idx == 2:
                if abs(it.pos[1] - self.Y_CONV_PICK) <= conv_speed * dt_s * 1.25:
                    it.pos[1] = self.Y_CONV_PICK
                    self.r_in[1] = True
                    self.conv_running = False
                elif self.conv_running:
                    it.pos[1] += self.conv_dir * conv_speed * dt_s
                    if it.pos[1] < P.CONV_Y0 + 15.0:
                        it.pos[1] = P.GANTRY_Y

        if abs(self.turntable_deg - self.turntable_target_deg) > 0.2:
            diff = self.turntable_target_deg - self.turntable_deg
            step_deg = math.copysign(min(abs(diff), 185.0 * dt_s), diff)
            self.turntable_deg = self.turntable_deg + step_deg
            ang_rad = math.radians(step_deg)
            ca, sa = math.cos(ang_rad), math.sin(ang_rad)
            for it in self.items:
                if it.state == "turntable":
                    rx = it.pos[0] - P.TT_X
                    ry = it.pos[1] - P.TT_Y
                    it.pos[0] = P.TT_X + (rx * ca - ry * sa)
                    it.pos[1] = P.TT_Y + (rx * sa + ry * ca)
                    it.yaw_deg += step_deg

        prev_b1, prev_c1 = self.b1_mm, self.c1_mm
        c_pick_lab3 = -(P.GANTRY_MAG_Z0 - 14.0)

        # --- Chu trình Gantry Lắp nắp tự động (Mode 0: ASM_*) ---
        if self.gantry_phase == "ASM_GO_LID":
            r1_tcp_y = float(self.r1.forward_kinematics(self.q1, in_world=True)[-1][1, 3])
            if r1_tcp_y < 15.0:
                diff_b = P.GANTRY_LID_B1 - self.b1_mm
                if abs(diff_b) > 0.5:
                    self.b1_mm = self.b1_mm + math.copysign(min(abs(diff_b), 340.0 * dt_s), diff_b)
                else:
                    self.b1_mm = P.GANTRY_LID_B1
            if abs(self.b1_mm - P.GANTRY_LID_B1) <= 0.6 and abs(self.turntable_deg - self.turntable_target_deg) <= 0.6:
                self.turntable_deg = self.turntable_target_deg
                for it in self.items:
                    if it.state == "turntable":
                        it.pos[0] = P.TT_X
                        it.pos[1] = P.GANTRY_Y
                        it.yaw_deg = 0.0
                self.gantry_phase = "ASM_DOWN_LID"

        elif self.gantry_phase == "ASM_DOWN_LID":
            c_lid = -(P.GANTRY_MAG_Z0 - 9.5)   # z_mag = +9.5 mm hút nắp tại Ổ cấp nắp (88, 145)
            self.c1_mm = max(c_lid, self.c1_mm - 230.0 * dt_s)
            if abs(self.c1_mm - c_lid) <= 0.5:
                self.c1_mm = c_lid
                self.mag2_on = True
                tt_items = [it for it in self.items if it.state == "turntable"]
                self.gantry_carrying_lid_kind = tt_items[0].kind if tt_items else "box_lid"
                self.gantry_phase = "ASM_UP_LID"

        elif self.gantry_phase == "ASM_UP_LID":
            self.c1_mm = min(0.0, self.c1_mm + 240.0 * dt_s)
            if self.c1_mm >= -0.5:
                self.c1_mm = 0.0
                self.gantry_phase = "ASM_GO_TT"

        elif self.gantry_phase == "ASM_GO_TT":
            self.b1_mm = max(P.GANTRY_PICK_B1, self.b1_mm - 330.0 * dt_s)
            if abs(self.b1_mm - P.GANTRY_PICK_B1) <= 0.5:
                self.b1_mm = P.GANTRY_PICK_B1
                self.gantry_phase = "ASM_PRESS_LID"

        elif self.gantry_phase == "ASM_PRESS_LID":
            tt_items = [it for it in self.items if it.state == "turntable"]
            h_it = tt_items[0].size[2] if tt_items else 34.0
            c_press = -(P.GANTRY_MAG_Z0 - (h_it + 0.6))
            self.c1_mm = max(c_press, self.c1_mm - 220.0 * dt_s)
            if abs(self.c1_mm - c_press) <= 0.5:
                self.c1_mm = c_press
                self.gantry_carrying_lid_kind = ""
                if tt_items:
                    tt_items[0].has_lid = True
                    self.gantry_held_item = tt_items[0]
                    self.gantry_held_item.state = "gantry_held"
                self.gantry_phase = "ASM_UP_FULL"

        elif self.gantry_phase == "ASM_UP_FULL":
            self.c1_mm = min(0.0, self.c1_mm + 230.0 * dt_s)
            if self.c1_mm >= -0.5:
                self.c1_mm = 0.0
                self.io_out[0] = False
                self.gantry_phase = "ASM_GO_CONV"

        elif self.gantry_phase == "ASM_GO_CONV":
            self.b1_mm = min(0.0, self.b1_mm + 330.0 * dt_s)
            if self.b1_mm >= -0.5:
                self.b1_mm = 0.0
                # Chỉ hạ đặt hộp lên băng tải khi đoạn băng tải tới trạm viền mí R2 đang rảnh!
                conv_blocking = self.sensor_weld_busy() or any(
                    it.state == "conveyor" and (not it.welded) for it in self.items
                )
                if not conv_blocking:
                    self.gantry_phase = "ASM_PLACE_CONV"

        elif self.gantry_phase == "ASM_PLACE_CONV":
            h_it = self.gantry_held_item.size[2] if self.gantry_held_item is not None else 34.0
            c_drop = -(P.GANTRY_MAG_Z0 - (h_it + 0.8))
            self.c1_mm = max(c_drop, self.c1_mm - 220.0 * dt_s)
            if abs(self.c1_mm - c_drop) <= 0.5:
                self.c1_mm = c_drop
                self.mag2_on = False
                if self.gantry_held_item is not None:
                    self.gantry_held_item.state = "conveyor"
                    self.gantry_held_item.pos = np.array([P.CONV_X, P.GANTRY_Y, self.gantry_held_item.size[2] * 0.5])
                    self.gantry_held_item = None
                    if not self.sensor_weld_busy() and not self.sensor_exit_busy():
                        self.conv_dir = 1.0
                        self.conv_running = True
                self.gantry_phase = "UP_HOME"

        # --- Chu trình Gantry Bài thí nghiệm 3 (Lab 3) ---
        elif self.gantry_phase == "WAIT_TT_ROTATE":
            if abs(self.turntable_deg - self.turntable_target_deg) < 0.5:
                self.turntable_deg = self.turntable_target_deg
                for it in self.items:
                    if it.state == "turntable":
                        it.pos[0] = P.TT_X
                        it.pos[1] = P.GANTRY_Y
                self.gantry_phase = "MOVE_B1_TO_TT"
        elif self.gantry_phase == "MOVE_B1_TO_TT":
            self.b1_mm = max(P.GANTRY_PICK_B1, self.b1_mm - 230.0 * dt_s)
            if abs(self.b1_mm - P.GANTRY_PICK_B1) <= 0.5:
                self.b1_mm = P.GANTRY_PICK_B1
                self.gantry_phase = "DOWN_PICK_TT"
        elif self.gantry_phase == "DOWN_PICK_TT":
            self.c1_mm = max(c_pick_lab3, self.c1_mm - 170.0 * dt_s)
            if abs(self.c1_mm - c_pick_lab3) <= 0.5:
                self.c1_mm = c_pick_lab3
                self.mag2_on = True
                tt_items = [it for it in self.items if it.state == "turntable"]
                if tt_items:
                    self.gantry_held_item = tt_items[0]
                    self.gantry_held_item.state = "gantry_held"
                self.gantry_phase = "UP_FROM_TT"
        elif self.gantry_phase == "UP_FROM_TT":
            self.c1_mm = min(0.0, self.c1_mm + 170.0 * dt_s)
            if self.c1_mm >= -0.5:
                self.c1_mm = 0.0
                self.r_in[2] = False
                self.io_out[0] = False
                self.gantry_phase = "MOVE_B1_TO_CONV"
        elif self.gantry_phase == "MOVE_B1_TO_CONV":
            self.b1_mm = min(0.0, self.b1_mm + 230.0 * dt_s)
            if self.b1_mm >= -0.5:
                self.b1_mm = 0.0
                self.gantry_phase = "DOWN_PLACE_CONV"
        elif self.gantry_phase == "DOWN_PLACE_CONV":
            self.c1_mm = max(c_pick_lab3, self.c1_mm - 170.0 * dt_s)
            if abs(self.c1_mm - c_pick_lab3) <= 0.5:
                self.c1_mm = c_pick_lab3
                self.mag2_on = False
                if self.gantry_held_item is not None:
                    self.gantry_held_item.state = "conveyor"
                    self.gantry_held_item.pos = np.array([P.CONV_X, P.GANTRY_Y, self.gantry_held_item.size[2] * 0.5])
                    self.gantry_held_item = None
                    self.completed_count += 1
                    self.conv_dir = -1.0
                    self.conv_running = True
                self.gantry_phase = "UP_HOME"
        elif self.gantry_phase == "UP_HOME":
            self.c1_mm = min(0.0, self.c1_mm + 220.0 * dt_s)
            if self.c1_mm >= -0.5:
                self.c1_mm = 0.0
                self.gantry_phase = "RETRACT_B1_PARK"
        elif self.gantry_phase == "RETRACT_B1_PARK":
            self.b1_mm = max(P.GANTRY_PARK_B1, self.b1_mm - 260.0 * dt_s)
            if abs(self.b1_mm - P.GANTRY_PARK_B1) <= 0.5:
                self.b1_mm = P.GANTRY_PARK_B1
                self.gantry_phase = "IDLE"

        self._guard_gantry_step(prev_b1, prev_c1)

        if self.gantry_held_item is not None:
            head_x = P.GANTRY_X0 + self.b1_mm
            z_mag = P.GANTRY_MAG_Z0 + self.c1_mm
            self.gantry_held_item.pos = np.array([head_x, P.GANTRY_Y, z_mag - self.gantry_held_item.size[2] * 0.5])

    def _step_once(self, dt_s: float):
        self.sim_time += dt_s
        self._update_conveyor_and_peripherals(dt_s)
        self._consume_robot_queues()
        self._schedule_jobs_if_ready()
