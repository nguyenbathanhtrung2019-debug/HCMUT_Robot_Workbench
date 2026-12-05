#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_station_and_collision.py — Kiểm thử tự động toàn diện cho Dây chuyền Nhà máy Thông minh khép kín:
  1. Mode 0 (Chu trình khép kín: Gantry Lắp nắp + Hàn MOVL/MOVC + AI Kiểm lỗi OK/NG + R3 Phân loại + AGV Nhập kho):
     - Phôi đầu vào trên Palette A1–A3 là thân rỗng chưa có nắp (`has_lid == False`).
     - R1 gắp thân rỗng đặt lên Mâm xoay A1 -> Gantry B1–C1 hút nắp bạc từ Ổ cấp nắp (`gantry_carrying_lid_kind != ""`)
       dập khít lên thân (`has_lid == True`) rồi chuyển lên Băng tải.
     - R2 tự động hàn MOVL 4 cạnh / MOVC 360°.
     - Camera AI kiểm tra đồng thời Chất lượng (`S_VISION_NG`) & Hình dạng (`S_VISION_SQ`, `S_VISION_CYL`).
     - R3 loại phôi lỗi NG vào Thùng Phế Phẩm Đỏ (`rejected_ng_total >= 1`) và xếp phôi đạt OK vào 2 Thùng riêng biệt!
     - Khi đầy 4/4 SP, Xe tự hành AGV chạy dọc Line từ tới đón thùng hàng (`agv_cargo is not None`) và chở về xếp lên
       Kệ Kho Thành Phẩm 2 tầng (`agv_delivered_count >= 1`, `len(warehouse_cartons) >= 1`) — TUYỆT ĐỐI 0 VA CHẠM!
  2. Cả 5 chế độ (Mode 0..4) chạy tự động mượt mà KHÔNG XẢY RA BẤT KỲ VA CHẠM NÀO (`collision_count == 0`).
  3. Kiểm tra Giới hạn Chạm điểm 3D (Contact Limit Guard) cho R2, R3 và trục Gantry C1.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.station import StationController
from app.mathx import make_tool_down_rotation
from app import plant as P


def run_all_tests():
    ctrl = StationController(enable_hse=False)

    # 1. Mode 0: Nhà máy Thông minh khép kín (Gantry Lắp nắp + R2 Hàn + Camera AI OK/NG + R3 + Xe tự hành AGV)
    ctrl.set_logic_mode(0)
    assert any(not it.has_lid for it in ctrl.items), "Mode 0: Phôi đầu vào trên Palette A1-A3 phải là thân rỗng chưa có nắp!"

    seen = {k: False for k in ctrl.sensors}
    saw_gantry_lid = False
    saw_agv_cargo = False

    # Chạy đủ thời gian để Gantry lắp nắp nhiều lô, R3 loại NG + đóng đầy ít nhất 1 thùng 4/4 và AGV chở về Kệ Kho!
    for _ in range(4600):
        ctrl.step(0.025)
        for k, v in ctrl.sensors.items():
            if v:
                seen[k] = True
        if ctrl.gantry_carrying_lid_kind != "":
            saw_gantry_lid = True
        if ctrl.agv_cargo is not None:
            saw_agv_cargo = True

    assert saw_gantry_lid, "Gantry B1-C1 phải hút nắp từ Ổ cấp nắp tự động trong Mode 0!"
    assert ctrl.packed_sq_total >= 1, "Mode 0 R3 phải xếp được ít nhất 1 SP OK Vuông vào Thùng Trái!"
    assert ctrl.packed_cyl_total >= 1, "Mode 0 R3 phải xếp được ít nhất 1 SP OK Tròn vào Thùng Phải!"
    assert ctrl.rejected_ng_total >= 1, "Mode 0 R3 phải phát hiện và loại ít nhất 1 phôi lỗi NG vào Thùng Phế Phẩm Đỏ!"
    assert saw_agv_cargo, "Xe tự hành AGV phải tới đón và bốc thùng hàng đầy lên lưng con lăn!"
    assert ctrl.agv_delivered_count >= 1 and len(ctrl.warehouse_cartons) >= 1, (
        f"Xe tự hành AGV phải chở thùng đầy về Kệ Kho Thành Phẩm! delivered={ctrl.agv_delivered_count}"
    )
    assert ctrl.collision_count == 0, f"Mode 0 Nhà máy Thông minh không được va chạm! Gặp: {ctrl.contact_msg}"

    for s_req in (
        "S_PAL", "S_ROT_PART", "S_WELD", "S_EXIT",
        "S_VISION_SQ", "S_VISION_CYL", "S_VISION_NG", "S_PART_R1", "S_PART_R3"
    ):
        assert seen[s_req], f"Thiếu kích hoạt cảm biến {s_req} trong Mode 0!"

    print(
        f"[PASS] Mode 0 (Gantry Lắp nắp + AI OK/NG + R3 + AGV Kho): 0 va chạm | "
        f"OK Vuông={ctrl.packed_sq_total}, OK Tròn={ctrl.packed_cyl_total}, "
        f"Loại NG={ctrl.rejected_ng_total}, AGV Nhập kho={ctrl.agv_delivered_count} thùng"
    )

    # 2. Mode 4: Đóng đầy 4/4 SP Hàn Vuông (0% lỗi NG) -> Tự động xuất thùng & Gọi AGV nhập kho!
    ctrl.set_logic_mode(4)
    ctrl.set_ng_rate_mode(StationController.NG_RATE_MODES[1])  # 0% NG
    for _ in range(2800):
        ctrl.step(0.025)
    assert ctrl.packed_sq_total >= 4, f"Mode 4 phải đóng đủ >= 4 hộp vuông! Thực tế: {ctrl.packed_sq_total}"
    assert ctrl.shipped_sq_cartons >= 1, "Khi đủ 4/4 sản phẩm, Thùng Vuông phải xuất đi và gọi AGV!"
    assert ctrl.agv_delivered_count >= 1, "Mode 4 AGV phải vận chuyển thành công Thùng Vuông về Kệ Kho!"
    assert ctrl.collision_count == 0, f"Mode 4 đóng đầy 4 ngăn & gọi AGV không được va chạm! Gặp: {ctrl.contact_msg}"
    print(
        f"[PASS] Mode 4 (Đóng đủ 4 ngăn & AGV Nhập kho): 0 va chạm | "
        f"Tổng SP Vuông={ctrl.packed_sq_total}, Xuất={ctrl.shipped_sq_cartons}, AGV Kho={ctrl.agv_delivered_count}"
    )

    # 3. Mode 1: Gắp & Hàn nắp trụ tròn MOVC 360° + R3 xếp vào Thùng Tròn (0 va chạm!)
    ctrl.set_ng_rate_mode(StationController.NG_RATE_MODES[1])  # 0% NG để kiểm tra đóng Thùng Tròn ngay từ SP đầu
    ctrl.set_logic_mode(1)
    for _ in range(580):
        ctrl.step(0.025)
    assert ctrl.packed_cyl_total >= 1, "Mode 1 R3 phải xếp được ít nhất 1 hộp trụ tròn vào Thùng Tròn!"
    assert ctrl.collision_count == 0, f"Mode 1 tự động không được va chạm! Gặp: {ctrl.contact_msg}"
    print("[PASS] Mode 1 (Hàn trụ tròn MOVC & R3 Đóng thùng Tròn): 0 va chạm, thành phẩm =", ctrl.packed_cyl_total)

    # 4. Mode 2: Bài 1 Xếp chồng Palette (0 va chạm!)
    ctrl.set_logic_mode(2)
    for _ in range(320):
        ctrl.step(0.025)
    assert ctrl.stack_b_count >= 1, "Mode 2 phải xếp chồng được phôi lên ô B!"
    assert ctrl.collision_count == 0, f"Mode 2 tự động không được va chạm! Gặp: {ctrl.contact_msg}"
    print("[PASS] Mode 2 (Bài 1 Palette): 0 va chạm, xếp chồng ô B =", ctrl.stack_b_count)

    # 5. Mode 3: Bài 3 Vòng tuần hoàn Băng tải -> R1 -> Mâm xoay A1 -> Thanh trượt B1/C1 (0 va chạm!)
    ctrl.set_logic_mode(3)
    seen_rot_3 = False
    for _ in range(480):
        ctrl.step(0.025)
        if ctrl.sensors["S_ROT_PART"]:
            seen_rot_3 = True
    assert seen_rot_3, "Mode 3 phải kích hoạt cảm biến S_ROT_PART trên mâm xoay!"
    assert ctrl.completed_count >= 1, "Mode 3 Gantry phải chuyển thành công phôi về lại băng tải!"
    assert ctrl.collision_count == 0, f"Mode 3 tự động không được va chạm! Gặp: {ctrl.contact_msg}"
    print("[PASS] Mode 3 (Bài 3 Mâm xoay & Gantry B1/C1): 0 va chạm, vòng tuần hoàn =", ctrl.completed_count)

    # 6. KIỂM TRA CHẶN CỨNG GIỚI HẠN CHẠM ĐIỂM KHI JOG R2 & R3
    ctrl.set_logic_mode(0)
    ctrl.clear_all_items()
    ctrl.pendant_mode = "TEACH"
    ctrl.sim_running = False
    ctrl.coord_mode = "CART"
    ctrl.manual_speed = "FAST"

    ctrl.q2 = ctrl.r2.inverse_kinematics([215.0, P.Y_WELD, 55.0], make_tool_down_rotation(180.0), np.zeros(6), in_world=True)
    for _ in range(30):
        ctrl._apply_jog_step(1, 2, -1, high_speed=True, dt_scale=1.0)
    tcp_r2_world = ctrl.r2.forward_kinematics(ctrl.q2, in_world=True)[-1][:3, 3]
    print(f"[TEST LIMIT R2 Z-] TCP R2 dừng cứng tại Z = {tcp_r2_world[2]:.2f} mm | Cảnh báo: {ctrl.contact_msg}")
    assert ctrl.collision_count > 0 and ctrl.contact_msg != "", "Phải phát hiện và chặn giới hạn chạm điểm R2!"
    assert -0.9 <= tcp_r2_world[2] <= 2.5

    for _ in range(12):
        ctrl._apply_jog_step(1, 2, +1, high_speed=False, dt_scale=1.0)
    assert ctrl.contact_msg == "", "Cảnh báo chạm R2 phải tự xóa khi đã rút lên vùng an toàn!"

    # Cố tình Jog R3 đi xuyên xuống đáy Thùng Vuông -> phải bị chặn cứng tại mặt đáy thùng!
    ctrl.q3 = ctrl.r3.inverse_kinematics([P.BOX_SQ_HOME_XY[0], P.BOX_SQ_HOME_XY[1], 45.0],
                                         make_tool_down_rotation(0.0), np.zeros(6), in_world=True)
    for _ in range(30):
        ctrl._apply_jog_step(2, 2, -1, high_speed=True, dt_scale=1.0)
    tcp_r3_world = ctrl.r3.forward_kinematics(ctrl.q3, in_world=True)[-1][:3, 3]
    print(f"[TEST LIMIT R3 Z-] TCP R3 dừng cứng tại Z = {tcp_r3_world[2]:.2f} mm | Cảnh báo: {ctrl.contact_msg}")
    assert ctrl.contact_msg.startswith("R3:"), "Phải phát hiện và chặn giới hạn chạm điểm cho Robot R3!"

    # 7. KIỂM TRA GIỚI HẠN TRỤC C1 CỦA GANTRY
    ctrl.reset_alarm()
    ctrl.b1_mm = 0.0
    for _ in range(30):
        ctrl.jog_external_axis("C1", -10.0)
    z_mag_min = P.GANTRY_MAG_Z0 + ctrl.c1_mm
    print(f"[TEST LIMIT C1] Đáy nam châm C1 dừng cứng tại Z = {z_mag_min:.2f} mm (c1_mm = {ctrl.c1_mm:.1f})")
    assert z_mag_min >= 1.0
    print("ALL SMART FACTORY (GANTRY LID + AI OK/NG + R3 + AGV) & COLLISION TESTS PASSED 100%!")


if __name__ == "__main__":
    run_all_tests()
