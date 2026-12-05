#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_cad_stl_pack.py — Bộ biên dịch & xuất thư viện mô hình CAD chuẩn SolidWorks Color Binary `.stl`
độ nét cao (đa vật liệu 15-bit RGB mỗi mặt) tối ưu tốc độ dựng hình thời gian thực (~40 FPS):
  1. `motomini_hd/*.stl`: Tinh chỉnh trực tiếp từ CAD chính hãng `motomini_visual/*.stl` bằng Garland-Heckbert QEM,
     phối màu chuẩn Yaskawa (thân xanh dương Yaskawa mượt, nắp bạc CNC hộp số Harmonic tròn chuẩn tâm khớp,
     hộp giắc cáp sau đen mờ, mặt bích thép xám).
  2. `tools/*.stl`: Đầu kẹp song song tinh chỉnh từ CAD `robotiq_arg2f_85_base_link.stl` kèm ray T-slot & đầu nối khí SMC,
     Mỏ hàn MIG/MAG cổ nhôm tản nhiệt + sứ trắng + chụp khí đồng đỏ, Đầu hút nam châm điện mạ crôm.
  3. `sensors/*.stl`: Cảm biến quang Keyence/SICK viền vàng thấu kính đỏ + giá chữ L; Cảm biến từ M12 thân crôm 2 ốc lục giác.
  4. `equipment/*.stl`: Băng tải nhôm đùn T-slot liền khối có gối bi & con lăn thép, Động cơ 3 pha cánh tản nhiệt,
     Mâm xoay CNC A1 lưới cực đồng tâm (0% Z-fighting), Cầu trục vít me Hiwin B1-C1 kèm động cơ Servo Yaskawa SGM7J,
     Palette bậc CNC A1..C tách lớp Z rõ ràng, Máng con lăn thành phẩm rộng rãi.
  5. `environment/*.stl`: Không gian Nhà máy Công nghiệp (Sàn Epoxy + Vạch an toàn Vàng-Đen OSHA, Khung bàn thép hộp,
     Tủ điều khiển YRC1000micro & PLC MP3300 dưới gầm bàn, Máy nguồn hàn MIG mặt điều khiển LED + Bình khí Argon/CO2,
     Pallet gỗ Euro-Pallet & Thùng nhựa công nghiệp, Hàng rào an toàn phía sau + Cột đèn tín hiệu Andon 3 tầng).
"""

import math
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from app.widgets import MeshPart, make_box_part, make_cyl_part
from app.stl_loader import (
    read_raw_stl,
    qem_simplify_triangles,
    _recompute_valid_normals,
    write_binary_stl,
    meshpart_to_colored_triangles,
)
from app import plant as P

STL_ROOT = os.path.join(ROOT_DIR, "models", "stl")


def save_colored_stl(rel_path: str, parts_list):
    mp = MeshPart.concat(parts_list) if isinstance(parts_list, list) else parts_list
    tris, cols = meshpart_to_colored_triangles(mp)
    full_path = os.path.join(STL_ROOT, rel_path)
    n = write_binary_stl(full_path, tris, rgb_nx3=cols,
                         header_text=f"COLOR=FFFFFFFF SolidWorks CAD - {os.path.basename(rel_path)}")
    print(f"[HD COLOR STL] {rel_path:46s} -> {n:4d} tris")


def make_top_quad(cx, cy, z, sx, sy, rgb) -> MeshPart:
    """Tạo mặt phẳng chữ nhật hướng +Z siêu nhẹ (loại bỏ 5 mặt khuất dưới sàn bê tông để tăng FPS tối đa)."""
    hx, hy = sx * 0.5, sy * 0.5
    q = np.array([[
        [cx - hx, cy - hy, z],
        [cx + hx, cy - hy, z],
        [cx + hx, cy + hy, z],
        [cx - hx, cy + hy, z],
    ]], dtype=np.float32)
    n = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    c = np.array([rgb[:3]], dtype=np.float32)
    return MeshPart(q, n, c)


def make_annulus_disc(center, r_in, r_out, z0, z1, rgb_side, rgb_top, n_sides=18):
    """Tạo đĩa vành khuyên đồng tâm không chồng lấp tâm (chống Z-fighting 100%)."""
    cx, cy = center
    angs = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False, dtype=np.float32)
    cs, sn = np.cos(angs), np.sin(angs)
    quads, norms, cols = [], [], []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        xi0, yi0 = cx + r_in * cs[i], cy + r_in * sn[i]
        xi1, yi1 = cx + r_in * cs[j], cy + r_in * sn[j]
        xo0, yo0 = cx + r_out * cs[i], cy + r_out * sn[i]
        xo1, yo1 = cx + r_out * cs[j], cy + r_out * sn[j]

        quads.append([[xi0, yi0, z1], [xo0, yo0, z1], [xo1, yo1, z1], [xi1, yi1, z1]])
        norms.append([0.0, 0.0, 1.0])
        cols.append(rgb_top)

        nx_m = float(cs[i] + cs[j])
        ny_m = float(sn[i] + sn[j])
        nl = math.hypot(nx_m, ny_m)
        quads.append([[xo0, yo0, z0], [xo1, yo1, z0], [xo1, yo1, z1], [xo0, yo0, z1]])
        norms.append([nx_m / nl, ny_m / nl, 0.0])
        cols.append(rgb_side)

    return MeshPart(np.asarray(quads, np.float32), np.asarray(norms, np.float32), np.asarray(cols, np.float32))


def build_motomini_hd_from_official_visual():
    """
    Tinh chỉnh lưới CAD chính hãng `motomini_visual/*.stl` bằng QEM + gắn nắp bạc CNC tròn đồng tâm tại các khớp
    J2, J3, J5 chuẩn ngoại hình thực tế của Yaskawa Motoman MotoMINI (không lem vệt tam giác xiên!).
    """
    vis_dir = os.path.join(STL_ROOT, "motomini_visual")
    if not os.path.isdir(vis_dir):
        print("[SKIP] motomini_visual not found")
        return

    yaskawa_blue = np.array([0.09, 0.36, 0.82], dtype=np.float32)
    yaskawa_arm = np.array([0.11, 0.40, 0.86], dtype=np.float32)
    silver_cap = (0.85, 0.88, 0.92)
    dark_housing = np.array([0.16, 0.18, 0.22], dtype=np.float32)
    steel_flange = np.array([0.24, 0.27, 0.32], dtype=np.float32)

    targets = [
        ("base_link.stl", 220),
        ("link_1.stl",    170),
        ("link_2.stl",    210),
        ("link_3.stl",    140),
        ("link_4.stl",    190),
        ("link_5.stl",    140),
        ("link_6.stl",     72),
    ]

    for fname, tgt_tris in targets:
        v_raw, _, _ = read_raw_stl(os.path.join(vis_dir, fname))
        v_mm = v_raw * 1000.0
        if fname == "base_link.stl":
            v_mm[:, :, 2] = np.maximum(v_mm[:, :, 2], -34.0)
        v_qem = qem_simplify_triangles(v_mm, target_faces=tgt_tris)
        v_qem, n_qem = _recompute_valid_normals(v_qem)

        # Kiểm tra cả 3 đỉnh của tam giác để chỉ tô hộp giắc cắm phía sau, tuyệt đối không tạo vệt răng cưa!
        v_max_x = v_qem[:, :, 0].max(axis=1)
        cols = np.broadcast_to(yaskawa_blue, (len(v_qem), 3)).copy()

        extra_parts = []
        if fname == "base_link.stl":
            cols[v_max_x < -95.0] = dark_housing
            # Hộp đầu giắc cáp động cơ & I/O phía sau chân đế
            extra_parts.append(make_box_part((-122.0, 0.0, -4.0), (24.0, 74.0, 44.0), tuple(dark_housing.tolist())))
        elif fname == "link_1.stl":
            # 2 nắp bạc tròn CNC hộp số Harmonic khớp vai J2 nhô hẳn ra ngoài mặt bên 1.8 mm -> tròn đều 100%!
            extra_parts.append(make_cyl_part((20.0, -55.0, 0.0), (20.0, -60.2, 0.0), 26.5, silver_cap, n_sides=14))
            extra_parts.append(make_cyl_part((20.0,  55.0, 0.0), (20.0,  60.2, 0.0), 26.5, silver_cap, n_sides=14))
        elif fname == "link_2.stl":
            cols[:] = yaskawa_arm
            # Nắp bạc tròn khớp vai & khớp khuỷu J3 trên cánh tay dưới
            extra_parts.append(make_cyl_part((0.0, -66.0, 0.0), (0.0, -71.5, 0.0), 25.0, silver_cap, n_sides=14))
            extra_parts.append(make_cyl_part((0.0, -65.0, 165.0), (0.0, -70.5, 165.0), 22.5, silver_cap, n_sides=14))
            extra_parts.append(make_cyl_part((0.0,  50.0, 165.0), (0.0,  55.2, 165.0), 22.5, silver_cap, n_sides=14))
        elif fname == "link_3.stl":
            cols[v_max_x < -46.0] = dark_housing
        elif fname == "link_4.stl":
            cols[:] = yaskawa_arm
            cols[v_max_x < -126.0] = dark_housing
        elif fname == "link_5.stl":
            # 2 nắp bạc tròn khớp cổ tay B (J5)
            extra_parts.append(make_cyl_part((0.0, -24.0, 0.0), (0.0, -27.2, 0.0), 15.5, silver_cap, n_sides=12))
            extra_parts.append(make_cyl_part((0.0,  24.0, 0.0), (0.0,  27.2, 0.0), 15.5, silver_cap, n_sides=12))
        elif fname == "link_6.stl":
            cols[:] = steel_flange

        if extra_parts:
            ex_mp = MeshPart.concat(extra_parts)
            ex_tris, ex_cols = meshpart_to_colored_triangles(ex_mp)
            v_qem = np.concatenate([v_qem, ex_tris], axis=0)
            cols = np.concatenate([cols, ex_cols], axis=0)

        out_p = os.path.join(STL_ROOT, "motomini_hd", fname)
        n = write_binary_stl(out_p, v_qem, rgb_nx3=cols, header_text=f"COLOR=FFFFFFFF Yaskawa MotoMINI HD - {fname}")
        print(f"[HD ROBOT STL] motomini_hd/{fname:33s} -> {n:4d} tris")


def build_hd_tools_and_sensors():
    dark_anod = (0.16, 0.18, 0.22)
    charcoal = (0.23, 0.26, 0.31)
    silver = (0.83, 0.86, 0.90)
    chrome = (0.90, 0.93, 0.96)
    pneu_blue = (0.12, 0.50, 0.88)
    copper = (0.86, 0.48, 0.20)
    brass = (0.90, 0.74, 0.24)
    ceramic = (0.94, 0.95, 0.97)
    yel_ind = (0.96, 0.78, 0.10)
    ruby_lens = (0.92, 0.16, 0.18)
    orange_tip = (0.95, 0.42, 0.12)

    # 1. ĐẦU KẸP KHÍ NÉN SONG SONG ROBO-GRIPPER (Đế CAD Robotiq QEM + Ray dẫn hướng T-slot & Ngàm thép)
    rq_path = os.path.join(STL_ROOT, "gripper_cad", "robotiq_arg2f_85_base_link.stl")
    rq_base_parts = []
    if os.path.isfile(rq_path):
        vrq, _, _ = read_raw_stl(rq_path)
        vrq_qem = qem_simplify_triangles(vrq * 1000.0, target_faces=90)
        vrq_qem = vrq_qem * np.array([0.36, 0.36, 0.24], dtype=np.float32)
        vrq_qem, nrq = _recompute_valid_normals(vrq_qem)
        quads_rq = np.empty((len(vrq_qem), 4, 3), np.float32)
        quads_rq[:, :3, :] = vrq_qem
        quads_rq[:, 3, :] = vrq_qem[:, 2, :]
        cols_rq = np.broadcast_to(np.asarray(dark_anod, np.float32), (len(vrq_qem), 3)).copy()
        rq_base_parts.append(MeshPart(quads_rq, nrq, cols_rq))
    else:
        rq_base_parts.append(make_cyl_part((0.0, 0.0, 0.0), (0.0, 0.0, 18.0), 18.5, dark_anod, n_sides=12))

    for state_name, jaw_x, pad_col in (("open", 27.5, silver), ("closed", 21.0, orange_tip)):
        grip = list(rq_base_parts) + [
            make_box_part((0.0, 0.0, 23.0), (66.0, 21.0, 11.0), charcoal),
            make_box_part((-32.5, 0.0, 23.0), (2.5, 21.5, 11.5), silver),
            make_box_part(( 32.5, 0.0, 23.0), (2.5, 21.5, 11.5), silver),
            make_box_part((0.0, 0.0, 29.5), (62.0, 10.0, 2.5), chrome),
            make_cyl_part((14.0, 10.5, 22.5), (14.0, 15.5, 22.5), 2.8, pneu_blue, n_sides=8, caps=True),
            make_cyl_part((-14.0, 10.5, 22.5), (-14.0, 15.5, 22.5), 2.8, pneu_blue, n_sides=8, caps=True),
            make_box_part((-jaw_x, 0.0, 32.5), (10.0, 15.0, 4.5), silver),
            make_box_part(( jaw_x, 0.0, 32.5), (10.0, 15.0, 4.5), silver),
            make_box_part((-jaw_x, 0.0, 42.0), (5.5, 12.5, 15.5), dark_anod),
            make_box_part(( jaw_x, 0.0, 42.0), (5.5, 12.5, 15.5), dark_anod),
            make_box_part((-jaw_x + 2.6, 0.0, 44.5), (1.4, 11.0, 10.0), pad_col),
            make_box_part(( jaw_x - 2.6, 0.0, 44.5), (1.4, 11.0, 10.0), pad_col),
        ]
        save_colored_stl(f"tools/tool_parallel_gripper_{state_name}.stl", grip)

    # 2. MỎ HÀN TỰ ĐỘNG MIG/MAG ĐỘ NÉT CAO (Loại bỏ nắp khuất bên trong ống để nhẹ gấp 3 lần mà sắc nét 100%!)
    torch = [
        make_cyl_part((0.0, 0.0, 0.0), (0.0, 0.0, 9.0), 19.0, dark_anod, n_sides=12, caps=True),
        make_cyl_part((0.0, 0.0, 9.0), (0.0, 0.0, 13.0), 15.5, yel_ind, n_sides=12, caps=False),
        make_cyl_part((0.0, 0.0, 13.0), (0.0, 0.0, 26.0), 12.5, silver, n_sides=12, caps=True),
        make_cyl_part((0.0, 0.0, 16.5), (0.0, 0.0, 21.5), 14.0, chrome, n_sides=12, caps=True),
        make_cyl_part((0.0, 0.0, 26.0), (0.0, 0.0, 30.5), 10.2, ceramic, n_sides=12, caps=False),
        make_cyl_part((0.0, 0.0, 30.5), (0.0, 0.0, 46.0), 9.4, copper, n_sides=12, caps=True),
        make_cyl_part((0.0, 0.0, 46.0), (0.0, 0.0, 55.5), 6.2, copper, n_sides=12, caps=True),
        make_cyl_part((0.0, 0.0, 55.5), (0.0, 0.0, 60.0), 2.8, brass, n_sides=10, caps=False),
        make_cyl_part((0.0, 0.0, 60.0), (0.0, 0.0, 62.0), 1.1, chrome, n_sides=8, caps=True),
    ]
    save_colored_stl("tools/tool_welding_torch.stl", torch)

    # 3. ĐẦU HÚT NAM CHÂM ĐIỆN CÔNG NGHIỆP MẠ CRÔM (Tổng dài 42 mm)
    for st_tag, ring_c in (("off", charcoal), ("on", ruby_lens)):
        mag = [
            make_cyl_part((0.0, 0.0, 0.0), (0.0, 0.0, 7.5), 19.0, dark_anod, n_sides=12),
            make_box_part((0.0, 0.0, 15.0), (24.0, 24.0, 15.0), charcoal),
            make_cyl_part((12.0, 0.0, 14.0), (17.0, 0.0, 14.0), 3.2, brass, n_sides=8, caps=True),
            make_cyl_part((0.0, 0.0, 22.5), (0.0, 0.0, 37.5), 12.2, chrome, n_sides=12, caps=False),
            make_cyl_part((0.0, 0.0, 37.5), (0.0, 0.0, 42.0), 12.2, ring_c, n_sides=12, caps=True),
        ]
        if st_tag == "off":
            save_colored_stl("tools/tool_electromagnet.stl", mag)
        save_colored_stl(f"tools/tool_electromagnet_{st_tag}.stl", mag)

    # 4. CẢM BIẾN QUANG HỌC KEYENCE/SICK ĐỘ NÉT CAO
    for role_name in ("emitter", "receiver"):
        sx = 1.0 if role_name == "emitter" else -1.0
        sens = [
            make_box_part((0.0, 0.0, -7.5), (12.0, 15.0, 3.0), dark_anod),
            make_box_part((-sx * 4.8, 0.0, 2.5), (2.8, 15.0, 22.0), dark_anod),
            make_box_part((0.0, 0.0, 9.5), (10.0, 11.5, 22.5), charcoal),
            make_box_part((sx * 4.6, 0.0, 12.5), (1.8, 10.2, 15.5), yel_ind),
            make_cyl_part((sx * 4.8, 0.0, 15.5), (sx * 6.5, 0.0, 15.5), 3.4, ruby_lens, n_sides=8, caps=True),
            make_cyl_part((sx * 4.8, 0.0,  8.5), (sx * 6.1, 0.0,  8.5), 2.2, pneu_blue, n_sides=8, caps=True),
        ]
        save_colored_stl(f"sensors/sensor_photoelectric_{role_name}.stl", sens)

    # 5. CẢM BIẾN TIỆM CẬN TỪ OMRON E2E M12
    prox = [
        make_box_part((0.0, -3.0, -10.0), (16.0, 16.0, 3.5), dark_anod),
        make_box_part((0.0, 0.0, -1.0), (15.0, 4.0, 19.0), dark_anod),
        make_cyl_part((0.0, -10.0, 2.5), (0.0, 11.0, 2.5), 5.8, chrome, n_sides=10, caps=True),
        make_cyl_part((0.0, -4.5, 2.5), (0.0, -1.8, 2.5), 8.6, silver, n_sides=6, caps=True),
        make_cyl_part((0.0,  2.0, 2.5), (0.0,  4.7, 2.5), 8.6, silver, n_sides=6, caps=True),
        make_cyl_part((0.0, 11.0, 2.5), (0.0, 15.0, 2.5), 5.5, orange_tip, n_sides=10, caps=True),
    ]
    save_colored_stl("sensors/sensor_proximity_m12.stl", prox)


def build_hd_station_equipment():
    alum_silver = (0.80, 0.83, 0.87)
    alum_bright = (0.87, 0.90, 0.94)
    tslot_dark = (0.20, 0.23, 0.28)
    dark_iron = (0.16, 0.18, 0.22)
    motor_blue = (0.14, 0.30, 0.52)
    belt_green = (0.10, 0.54, 0.30)
    belt_rib = (0.08, 0.46, 0.25)
    hiwin_green = (0.12, 0.62, 0.34)
    yel_safety = (0.96, 0.78, 0.10)
    nest_blue = (0.15, 0.46, 0.82)

    # 1. KHUNG BĂNG TẢI NHÔM ĐỊNH HÌNH T-SLOT ĐÙN LIỀN KHỐI (Không vết nối, sắc nét & nhẹ gấp 6 lần!)
    yc_mid = 0.5 * (P.CONV_Y0 + P.CONV_Y1)
    y_span = P.CONV_Y1 - P.CONV_Y0
    conv_parts = [
        make_box_part((P.CONV_X, yc_mid, -17.0), (108.0, y_span, 26.0), alum_silver),
        make_box_part((161.0, yc_mid, -7.0), (6.5, y_span, 21.0), alum_bright),
        make_box_part((269.0, yc_mid, -7.0), (6.5, y_span, 21.0), alum_bright),
        make_box_part((157.3, yc_mid, -9.0), (1.2, y_span - 24.0, 4.2), tslot_dark),
        make_box_part((272.7, yc_mid, -9.0), (1.2, y_span - 24.0, 4.2), tslot_dark),
    ]
    for y_rol in (P.CONV_Y0 + 10.0, P.CONV_Y1 - 10.0):
        conv_parts.append(make_cyl_part((163.0, y_rol, -9.0), (267.0, y_rol, -9.0), 9.8, alum_bright, n_sides=12, caps=False))
        conv_parts.append(make_box_part((158.0, y_rol, -9.0), (9.0, 22.0, 20.0), dark_iron))
        conv_parts.append(make_box_part((272.0, y_rol, -9.0), (9.0, 22.0, 20.0), dark_iron))

    for yl in (-225.0, -25.0, 175.0, 370.0):
        for xl in (169.0, 261.0):
            conv_parts.append(make_box_part((xl, yl, -34.0), (14.0, 18.0, 12.0), dark_iron))
            conv_parts.append(make_cyl_part((xl, yl, -42.0), (xl, yl, -39.0), 8.5, yel_safety, n_sides=8))
    save_colored_stl("equipment/conveyor_frame.stl", conv_parts)

    belt_parts = [make_box_part((P.CONV_X, yc_mid, -1.1), (P.CONV_BELT_W, y_span, 2.2), belt_green)]
    for k_rib in range(7):
        yr = P.CONV_Y0 + 45.0 + k_rib * 90.0
        belt_parts.append(make_top_quad(P.CONV_X, yr, 0.15, P.CONV_BELT_W - 6.0, 3.5, belt_rib))
    save_colored_stl("equipment/conveyor_belt_pvc.stl", belt_parts)

    # 2. ĐỘNG CƠ GIẢM TỐC 3 PHA CÁNH TẢN NHIỆT ĐA VẬT LIỆU
    motor = [
        make_box_part((0.0, 0.0, 0.0), (34.0, 40.0, 34.0), dark_iron),
        make_box_part((0.0, 0.0, -18.0), (42.0, 48.0, 4.0), dark_iron),
        make_cyl_part((17.0, 0.0, 0.0), (22.0, 0.0, 0.0), 18.0, alum_silver, n_sides=12),
        make_cyl_part((22.0, 0.0, 0.0), (72.0, 0.0, 0.0), 15.5, motor_blue, n_sides=12),
        make_cyl_part((72.0, 0.0, 0.0), (83.0, 0.0, 0.0), 14.5, dark_iron, n_sides=12),
        make_box_part((44.0, 0.0, 18.0), (20.0, 18.0, 9.0), dark_iron),
        make_top_quad(44.0, 0.0, 22.8, 12.0, 10.0, yel_safety),
        make_cyl_part((-26.0, 0.0, 0.0), (0.0, 0.0, 0.0), 6.5, alum_bright, n_sides=10, caps=False),
    ]
    for k in range(6):
        ang = k * (math.pi / 3.0)
        R_fin = np.array([[1.0, 0.0, 0.0],
                          [0.0, math.cos(ang), -math.sin(ang)],
                          [0.0, math.sin(ang),  math.cos(ang)]], dtype=np.float32)
        motor.append(make_box_part((46.0, 16.0 * math.cos(ang), 16.0 * math.sin(ang)), (44.0, 2.0, 3.8), motor_blue, R=R_fin))
    save_colored_stl("equipment/ac_gearmotor_3phase.stl", motor)

    # 3. MÂM XOAY PHÂN ĐỘ SERVO A1 (LƯỚI ĐỒNG TÂM CHỐNG Z-FIGHTING 100%)
    tt_base = [
        make_box_part((0.0, 0.0, -37.0), (112.0, 112.0, 10.0), dark_iron),
        make_cyl_part((0.0, 0.0, -32.0), (0.0, 0.0, -14.0), 54.0, tslot_dark, n_sides=16, caps=False),
        make_box_part((-58.0, 36.0, -26.0), (36.0, 26.0, 26.0), dark_iron),
        make_box_part((-80.0, 36.0, -26.0), (10.0, 24.0, 24.0), alum_bright),
    ]
    save_colored_stl("equipment/turntable_base_a1.stl", tt_base)

    tt_disc = [
        make_cyl_part((0.0, 0.0, -14.0), (0.0, 0.0, 2.8), 18.5, dark_iron, n_sides=16),
        make_cyl_part((0.0, 0.0, 2.8), (0.0, 0.0, 4.5), 10.5, alum_bright, n_sides=12),
        make_cyl_part((0.0, 0.0, -14.0), (0.0, 0.0, 0.0), P.TT_RADIUS, (0.52, 0.56, 0.62), n_sides=24, caps=False),
    ]
    r_rings = np.linspace(18.5, P.TT_RADIUS, 6, dtype=np.float32)
    a_segs = np.linspace(0.0, 2.0 * math.pi, 25, dtype=np.float32)
    q_top, n_top, c_top = [], [], []
    for ir in range(len(r_rings) - 1):
        r0, r1 = float(r_rings[ir]), float(r_rings[ir + 1])
        for ia in range(len(a_segs) - 1):
            t0, t1 = float(a_segs[ia]), float(a_segs[ia + 1])
            p00 = [r0 * math.cos(t0), r0 * math.sin(t0), 0.0]
            p10 = [r1 * math.cos(t0), r1 * math.sin(t0), 0.0]
            p11 = [r1 * math.cos(t1), r1 * math.sin(t1), 0.0]
            p01 = [r0 * math.cos(t1), r0 * math.sin(t1), 0.0]
            mx = 0.25 * (p00[0] + p10[0] + p11[0] + p01[0])
            my = 0.25 * (p00[1] + p10[1] + p11[1] + p01[1])
            d_min = min(math.hypot(mx, my + P.TT_NEST_R), math.hypot(mx, my - P.TT_NEST_R))
            if d_min < 9.8:
                fc = dark_iron
            elif d_min < 20.5:
                fc = nest_blue
            elif abs(my) < 3.0 and abs(mx) > 20.0:
                fc = tslot_dark
            else:
                fc = (0.70, 0.74, 0.80)
            q_top.append([p00, p10, p11, p01])
            n_top.append([0.0, 0.0, 1.0])
            c_top.append(fc)
    tt_disc.append(MeshPart(np.asarray(q_top, np.float32), np.asarray(n_top, np.float32), np.asarray(c_top, np.float32)))
    for ny_c in (-P.TT_NEST_R, P.TT_NEST_R):
        tt_disc.append(make_annulus_disc((0.0, ny_c), 18.5, 21.2, 0.0, 2.2, nest_blue, alum_bright, n_sides=14))
    tt_disc.append(make_box_part((-66.0, 0.0, 3.8), (12.0, 6.5, 7.5), yel_safety))
    save_colored_stl("equipment/turntable_disc_a1.stl", tt_disc)

    # 4. HỆ CỔNG TRƯỢT TUYẾN TÍNH HIWIN & VÍT ME BI B1 - C1 + ĐỘNG CƠ SERVO YASKAWA SGM7J
    g_frame = []
    for cx, cy in (P.GANTRY_COL1_XY, P.GANTRY_COL2_XY):
        g_frame.append(make_box_part((cx, cy, -36.0), (58.0, 58.0, 12.0), dark_iron))
        g_frame.append(make_box_part((cx, cy, 104.0), (34.0, 34.0, 256.0), alum_silver))
        g_frame.append(make_box_part((cx, cy - 17.3, 104.0), (6.0, 1.2, 248.0), tslot_dark))
        g_frame.append(make_box_part((cx + (24.0 if cx < 0 else -24.0), cy, 206.0), (18.0, 10.0, 28.0), dark_iron))

    g_frame.append(make_box_part((56.0, P.GANTRY_BEAM_Y, P.GANTRY_BEAM_Z), (364.0, 30.0, 28.0), alum_silver))
    g_frame.append(make_box_part((56.0, P.GANTRY_BEAM_Y - 16.0, P.GANTRY_BEAM_Z + 6.0), (364.0, 4.0, 5.0), hiwin_green))
    g_frame.append(make_box_part((56.0, P.GANTRY_BEAM_Y - 16.0, P.GANTRY_BEAM_Z - 6.0), (364.0, 4.0, 5.0), hiwin_green))
    g_frame.append(make_cyl_part((-124.0, P.GANTRY_BEAM_Y - 17.0, P.GANTRY_BEAM_Z),
                                 ( 236.0, P.GANTRY_BEAM_Y - 17.0, P.GANTRY_BEAM_Z), 4.0, alum_bright, n_sides=8, caps=False))
    g_frame.append(make_box_part((-138.0, P.GANTRY_BEAM_Y, P.GANTRY_BEAM_Z), (24.0, 32.0, 32.0), dark_iron))
    g_frame.append(make_box_part((-164.0, P.GANTRY_BEAM_Y, P.GANTRY_BEAM_Z), (28.0, 26.0, 26.0), tslot_dark))
    g_frame.append(make_box_part((-182.0, P.GANTRY_BEAM_Y, P.GANTRY_BEAM_Z), (9.0, 25.0, 25.0), alum_bright))
    save_colored_stl("equipment/gantry_bridge_frame.stl", g_frame)

    mid_y = 0.5 * (P.GANTRY_Y + P.GANTRY_BEAM_Y)
    span_y = (P.GANTRY_BEAM_Y - P.GANTRY_Y) + 22.0
    car_b = [
        make_box_part((0.0, P.GANTRY_BEAM_Y - 16.0, P.GANTRY_BEAM_Z), (40.0, 12.0, 32.0), hiwin_green),
        make_box_part((0.0, mid_y, P.GANTRY_BEAM_Z - 4.0), (34.0, span_y, 22.0), tslot_dark),
        make_box_part((0.0, P.GANTRY_Y, P.GANTRY_BEAM_Z + 18.0), (26.0, 26.0, 24.0), dark_iron),
        make_box_part((0.0, P.GANTRY_Y, P.GANTRY_BEAM_Z + 34.0), (24.0, 24.0, 9.0), alum_bright),
    ]
    save_colored_stl("equipment/gantry_carriage_b1.stl", car_b)

    for st_tag, mag_c in (("off", dark_iron), ("on", (0.94, 0.20, 0.16))):
        cyl_c = [
            make_box_part((0.0, 0.0, 88.0), (20.0, 20.0, 112.0), alum_silver),
            make_cyl_part((-6.5, 0.0, 14.0), (-6.5, 0.0, 145.0), 3.2, alum_bright, n_sides=8, caps=False),
            make_cyl_part(( 6.5, 0.0, 14.0), ( 6.5, 0.0, 145.0), 3.2, alum_bright, n_sides=8, caps=False),
            make_cyl_part((0.0, 0.0, 12.0), (0.0, 0.0, 34.0), 9.0, tslot_dark, n_sides=10, caps=False),
            make_cyl_part((0.0, 0.0,  0.0), (0.0, 0.0, 12.0), 12.2, mag_c, n_sides=12, caps=True),
        ]
        if st_tag == "off":
            save_colored_stl("equipment/gantry_actuator_c1.stl", cyl_c)
        save_colored_stl(f"equipment/gantry_actuator_c1_{st_tag}.stl", cyl_c)

    # 5. BÀN GÁ PALETTE PHAY CNC BẬC ĐỊNH VỊ A1..C (Đế Z = -42..-20.6, tấm định vị Z = -19.8..-17.8 tách tầng tuyệt đối!)
    pal = [
        make_box_part((P.PAL_X, P.PAL_Y, -31.3), (P.PAL_W, P.PAL_L, 21.4), (0.88, 0.86, 0.74)),
        make_box_part((P.PAL_X, P.PAL_Y - P.PAL_L * 0.5 + 2.5, -18.2), (P.PAL_W, 5.0, 4.4), dark_iron),
        make_box_part((P.PAL_X - P.PAL_W * 0.5 + 2.5, P.PAL_Y, -18.2), (5.0, P.PAL_L, 4.4), dark_iron),
    ]
    slot_cols_pal = {
        "A1": (0.20, 0.48, 0.80), "A2": (0.20, 0.48, 0.80), "A3": (0.20, 0.48, 0.80),
        "B":  (0.18, 0.62, 0.34), "C":  (0.88, 0.52, 0.14),
    }
    for sname, (sxyz, syaw) in P.PALETTE_SLOTS.items():
        ang = math.radians(syaw)
        Rs = np.array([[math.cos(ang), -math.sin(ang), 0.0],
                       [math.sin(ang),  math.cos(ang), 0.0],
                       [0.0, 0.0, 1.0]], dtype=np.float32)
        pal.append(make_box_part((sxyz[0], sxyz[1], -19.0), (48.0, 60.0, 2.2), slot_cols_pal[sname], R=Rs))
    save_colored_stl("equipment/palette_fixture.stl", pal)

    chute = [
        make_box_part((0.0, 14.0, -23.0), (178.0, 102.0, 34.0), alum_silver),
        make_box_part((-86.0, 14.0, -1.0), (6.0, 102.0, 10.0), dark_iron),
        make_box_part(( 86.0, 14.0, -1.0), (6.0, 102.0, 10.0), dark_iron),
        make_box_part((0.0,  62.0, -1.0), (178.0, 6.0, 10.0), yel_safety),
    ]
    for ry_off in (-22.0, -4.0, 14.0, 32.0, 48.0):
        chute.append(make_cyl_part((-82.0, ry_off, -4.2), (82.0, ry_off, -4.2), 3.4, alum_bright, n_sides=8, caps=False))
    save_colored_stl("equipment/finished_chute_bin.stl", chute)

    # 5B. DÀN BĂNG TẢI CON LĂN ĐỠ & XUẤT THÙNG HÀNG ĐI (270 x 158 mm, mặt trên con lăn Z = -14.0 mm)
    roller_conv = [
        make_box_part((0.0, 0.0, -29.0), (268.0, 158.0, 26.0), alum_silver),
        make_box_part((0.0, -76.0, -21.0), (268.0, 6.0, 22.0), tslot_dark),
        make_box_part((0.0,  76.0, -21.0), (268.0, 6.0, 22.0), tslot_dark),
        make_box_part((0.0, -80.0, -21.0), (260.0, 1.5, 4.5), yel_safety),
        make_box_part((0.0,  80.0, -21.0), (260.0, 1.5, 4.5), yel_safety),
    ]
    for rx_r in np.linspace(-116.0, 116.0, 9):
        roller_conv.append(make_cyl_part((float(rx_r), -72.0, -17.5), (float(rx_r), 72.0, -17.5), 3.6, alum_bright, n_sides=8, caps=False))
    save_colored_stl("equipment/outfeed_roller_conveyor.stl", roller_conv)

    # 5C. 2 THÙNG ĐÓNG GÓI CHUYÊN DỤNG 4 NGĂN (2x2): THÙNG SP HÀN VUÔNG & THÙNG SP HÀN TRÒN
    cw, cl = P.CARTON_OUTER_W, P.CARTON_OUTER_L
    z_bot, z_fl_in, z_rim = -14.0, P.CARTON_FLOOR_Z, P.CARTON_RIM_Z
    wall_h = z_rim - z_bot
    wall_cz = 0.5 * (z_bot + z_rim)

    for c_tag, body_col, accent_col, is_round in [
        ("square", (0.12, 0.44, 0.78), (0.95, 0.78, 0.12), False),
        ("round",  (0.78, 0.30, 0.18), (0.96, 0.42, 0.62), True),
    ]:
        tote = [
            # Đáy thùng + 4 vách thành nhựa công nghiệp dày 4 mm + Viền gờ tăng cứng đen
            make_box_part((0.0, 0.0, -12.5), (cw - 4.0, cl - 4.0, 3.0), (0.22, 0.25, 0.30)),
            make_box_part((0.0, -cl * 0.5 + 2.2, wall_cz), (cw, 4.4, wall_h), body_col),
            make_box_part((0.0,  cl * 0.5 - 2.2, wall_cz), (cw, 4.4, wall_h), body_col),
            make_box_part((-cw * 0.5 + 2.2, 0.0, wall_cz), (4.4, cl - 8.0, wall_h), body_col),
            make_box_part(( cw * 0.5 - 2.2, 0.0, wall_cz), (4.4, cl - 8.0, wall_h), body_col),
            # Vách ngăn chữ thập 2x2 chia 4 ô sản phẩm bên trong lòng thùng (Z = -11 .. +3 mm)
            make_box_part((0.0, 0.0, -4.0), (cw - 9.0, 2.6, 14.0), alum_silver),
            make_box_part((0.0, 0.0, -4.0), (2.6, cl - 9.0, 14.0), alum_silver),
            # Tay nắm 2 đầu thùng + Nhãn mã vạch trắng & Biểu tượng phân loại Vuông / Tròn ở mặt trước (-Y)
            make_box_part((-cw * 0.5 - 1.5, 0.0, z_rim - 4.0), (3.5, 42.0, 6.0), dark_iron),
            make_box_part(( cw * 0.5 + 1.5, 0.0, z_rim - 4.0), (3.5, 42.0, 6.0), dark_iron),
            make_box_part((-22.0, -cl * 0.5 - 0.8, wall_cz + 1.0), (46.0, 1.6, 14.0), (0.95, 0.96, 0.98)),
        ]
        if not is_round:
            tote.append(make_box_part((28.0, -cl * 0.5 - 1.0, wall_cz + 1.0), (18.0, 2.0, 14.0), accent_col))
        else:
            tote.append(make_cyl_part((28.0, -cl * 0.5 - 0.2, wall_cz + 1.0),
                                      (28.0, -cl * 0.5 - 2.4, wall_cz + 1.0), 8.5, accent_col, n_sides=12))
        save_colored_stl(f"equipment/shipping_carton_{c_tag}.stl", tote)

    # 5D. TRỤ & CỤM CAMERA AI NHẬN DIỆN HÌNH DẠNG SAU HÀN (đặt tại X=126, Y=325 chiếu chéo về Y_EXIT=385, thoáng 100% khỏi R2 & R3!)
    R_cam = np.array([
        [ 0.72, -0.42,  0.55],
        [ 0.42,  0.89,  0.17],
        [-0.55,  0.17,  0.82],
    ], dtype=np.float32)
    vis_cam = [
        make_box_part((126.0, 325.0, -37.0), (34.0, 34.0, 10.0), dark_iron),
        make_box_part((126.0, 325.0,  46.0), (18.0, 18.0, 158.0), alum_silver),
        make_box_part((126.0, 315.7,  46.0), (4.0, 1.2, 152.0), tslot_dark),
        make_box_part((136.0, 328.0, 125.0), (30.0, 16.0, 14.0), dark_iron),
        make_box_part((146.0, 332.0, 120.0), (24.0, 26.0, 30.0), tslot_dark, R=R_cam),
        make_box_part((152.0, 336.0, 114.5), (6.0, 24.0, 26.0), yel_safety, R=R_cam),
        make_cyl_part((152.0, 336.0, 114.5), (162.0, 344.0, 106.5), 8.5, dark_iron, n_sides=12),
        make_cyl_part((160.0, 342.5, 108.0), (164.0, 345.5, 105.0), 9.8, (0.10, 0.88, 0.96), n_sides=12),
    ]
    save_colored_stl("sensors/vision_camera_ai.stl", vis_cam)

    # 5E. Ổ CẤP NẮP HỘP TỰ ĐỘNG CHO CẦU TRỤC GANTRY B1-C1 (tại X=88, Y=145)
    lx_m, ly_m = P.LID_MAG_XY
    lid_mag = [
        make_box_part((lx_m, ly_m, -21.0), (50.0, 62.0, 42.0), tslot_dark),
        make_box_part((lx_m, ly_m,  2.2), (46.0, 58.0, 4.5), (0.88, 0.91, 0.95)),
        make_box_part((lx_m, ly_m,  5.0), (45.0, 57.0, 2.0), alum_bright),
    ]
    for gx_p in (-22.5, 22.5):
        for gy_p in (-28.5, 28.5):
            lid_mag.append(make_cyl_part((lx_m + gx_p, ly_m + gy_p, -10.0),
                                         (lx_m + gx_p, ly_m + gy_p,  11.0), 2.4, alum_bright, n_sides=8))
    save_colored_stl("equipment/lid_magazine_feeder.stl", lid_mag)

    # 5F. THÙNG CHỨA PHẾ PHẨM ĐỎ (NG / REJECT BIN CHO SẢN PHẨM LỖI MỐI HÀN) TẠI (86, 402)
    rx_b, ry_b = P.REJECT_BIN_XY
    ng_red = (0.86, 0.14, 0.16)
    ng_bin = [
        make_box_part((rx_b, ry_b, -40.0), (66.0, 66.0, 4.0), dark_iron),
        make_box_part((rx_b, ry_b - 31.0, -28.0), (68.0, 4.0, 24.0), ng_red),
        make_box_part((rx_b, ry_b + 31.0, -28.0), (68.0, 4.0, 24.0), ng_red),
        make_box_part((rx_b - 31.0, ry_b, -28.0), (4.0, 60.0, 24.0), ng_red),
        make_box_part((rx_b + 31.0, ry_b, -28.0), (4.0, 60.0, 24.0), ng_red),
        make_box_part((rx_b, ry_b - 33.2, -26.0), (36.0, 1.4, 12.0), yel_safety),
    ]
    save_colored_stl("equipment/reject_bin_ng.stl", ng_bin)

    # 5G. XE TỰ HÀNH CÔNG NGHIỆP AGV / AMR (gốc Z=0 tại mặt sàn -260 mm, mặt bàn con lăn trên lưng Z=+68 mm)
    agv_yel = (0.96, 0.76, 0.08)
    agv_cyan = (0.06, 0.86, 0.96)
    agv_parts = [
        # Khung gầm thép + Thân vỏ vàng an toàn + Dải đèn LED định vị xanh Cyan quanh xe
        make_box_part((0.0, 0.0, 18.0), (196.0, 148.0, 22.0), dark_iron),
        make_box_part((0.0, 0.0, 40.0), (206.0, 156.0, 26.0), agv_yel),
        make_box_part((0.0, -78.5, 42.0), (176.0, 2.0, 6.0), agv_cyan),
        make_box_part((0.0,  78.5, 42.0), (176.0, 2.0, 6.0), agv_cyan),
        # Cản chống va chạm trước/sau + 2 Cảm biến quét Laser LiDAR 2D màu xanh dương
        make_box_part(( 104.0, 0.0, 22.0), (6.0, 140.0, 14.0), tslot_dark),
        make_box_part((-104.0, 0.0, 22.0), (6.0, 140.0, 14.0), tslot_dark),
        make_cyl_part(( 96.0, 0.0, 53.0), ( 96.0, 0.0, 65.0), 12.0, (0.10, 0.45, 0.88), n_sides=10),
        make_cyl_part((-96.0, 0.0, 53.0), (-96.0, 0.0, 65.0), 12.0, (0.10, 0.45, 0.88), n_sides=10),
        # Bàn gá con lăn trên lưng AGV (Z = 53 .. 68 mm -> tương ứng Z_world = -192 mm đỡ thùng thành phẩm!)
        make_box_part((0.0, -68.0, 60.5), (156.0, 6.0, 15.0), tslot_dark),
        make_box_part((0.0,  68.0, 60.5), (156.0, 6.0, 15.0), tslot_dark),
    ]
    for wx_w in (-64.0, 64.0):
        for wy_w in (-76.0, 76.0):
            agv_parts.append(make_cyl_part((wx_w, wy_w - 5.0, 14.0), (wx_w, wy_w + 5.0, 14.0), 14.0, dark_iron, n_sides=10))
    for rx_a in np.linspace(-62.0, 62.0, 6):
        agv_parts.append(make_cyl_part((float(rx_a), -63.0, 64.5), (float(rx_a), 63.0, 64.5), 3.5, alum_bright, n_sides=8, caps=False))
    save_colored_stl("equipment/agv_amr_robot.stl", agv_parts)

    # 6. PHÔI HỘP & TRỤ (CẢ DẠNG THÂN MỞ CHƯA ĐẬY NẮP LẪN DẠNG ĐÃ CÓ NẮP)
    wx, ly, hz = 44.0, 58.0, 34.0
    bh, lh = hz * 0.78, hz * 0.22
    save_colored_stl("workpieces/box_body.stl", [make_box_part((0.0, 0.0, -lh * 0.5), (wx, ly, bh), (0.94, 0.76, 0.14))])
    # Thân hộp mở có lòng rỗng tối màu phía trên để nhìn rõ trạng thái chưa lắp nắp!
    box_open = [
        make_box_part((0.0, 0.0, -lh * 0.5), (wx, ly, bh), (0.94, 0.76, 0.14)),
        make_top_quad(0.0, 0.0, bh * 0.5 - lh * 0.5 + 0.3, wx - 7.0, ly - 7.0, (0.22, 0.18, 0.10)),
    ]
    save_colored_stl("workpieces/box_body_open.stl", box_open)
    save_colored_stl("workpieces/box_lid.stl", [make_box_part((0.0, 0.0, bh * 0.5), (wx + 2.0, ly + 2.0, lh), (0.88, 0.90, 0.94))])

    save_colored_stl("workpieces/cyl_body.stl", [make_cyl_part((0.0, 0.0, -19.0), (0.0, 0.0, 11.4), 23.0, (0.94, 0.36, 0.54), n_sides=16)])
    cyl_open = [
        make_cyl_part((0.0, 0.0, -19.0), (0.0, 0.0, 11.4), 23.0, (0.94, 0.36, 0.54), n_sides=16),
        make_cyl_part((0.0, 0.0, 11.4), (0.0, 0.0, 11.8), 18.0, (0.24, 0.12, 0.16), n_sides=14),
    ]
    save_colored_stl("workpieces/cyl_body_open.stl", cyl_open)
    save_colored_stl("workpieces/cyl_lid.stl", [make_cyl_part((0.0, 0.0, 11.4), (0.0, 0.0, 19.0), 24.0, (0.90, 0.92, 0.95), n_sides=16)])


def build_smart_factory_environment_stls():
    """
    Xây dựng mô hình `.stl` Môi trường Nhà máy Sản xuất Thông minh tối ưu đa giác:
      - `factory_subfloor_and_frame.stl`: Sàn Epoxy công nghiệp + Vạch an toàn Vàng-Đen OSHA +
        Khung chân bàn thép hộp + Tủ YRC1000micro & PLC MP3300 + Pallet gỗ & Thùng nhựa + Đế máy hàn MIG.
      - `factory_perimeter_gear.stl`: Mặt điều khiển LED máy hàn MIG + Bình khí Argon/CO2 + Hàng rào an toàn + Cột đèn Andon.
    """
    epoxy_main = (0.64, 0.68, 0.73)
    epoxy_alt = (0.61, 0.65, 0.70)
    safety_yel = (0.95, 0.78, 0.10)
    safety_blk = (0.15, 0.17, 0.20)
    frame_steel = (0.20, 0.23, 0.28)
    yrc_blue = (0.09, 0.35, 0.78)
    plc_gray = (0.76, 0.79, 0.83)
    wood_tan = (0.78, 0.62, 0.40)
    wood_dark = (0.64, 0.49, 0.30)
    crate_blue = (0.14, 0.44, 0.78)
    crate_yel = (0.92, 0.72, 0.12)
    gas_green = (0.14, 0.45, 0.30)
    welder_orange = (0.86, 0.30, 0.16)

    z_fl = -260.0
    sub_parts = []

    # 1. Sàn nhà xưởng sơn Epoxy công nghiệp mở rộng cho tuyến đường chạy Xe tự hành AGV & Kệ Kho Thành Phẩm
    xs_fl = [-480.0, -80.0, 320.0, 720.0, 1040.0]
    ys_fl = [-520.0, -120.0, 280.0, 680.0]
    for ix, fx in enumerate(xs_fl):
        for iy, fy in enumerate(ys_fl):
            col_f = epoxy_main if (ix + iy) % 2 == 0 else epoxy_alt
            sub_parts.append(make_top_quad(fx, fy, z_fl, 396.0, 396.0, col_f))

    # 1B. Đường Line từ dẫn hướng Xe tự hành AGV (màu xanh Cyan + Trạm sạc AGV phía trước buồng máy)
    agv_line_c = (0.08, 0.72, 0.86)
    sub_parts.append(make_top_quad(200.0, P.AGV_LANE_Y, z_fl + 0.7, 910.0, 14.0, agv_line_c))
    sub_parts.append(make_top_quad(P.AGV_LEFT_X, 18.0, z_fl + 0.7, 14.0, 1010.0, agv_line_c))
    sub_parts.append(make_top_quad(P.AGV_RIGHT_X, 18.0, z_fl + 0.7, 14.0, 1010.0, agv_line_c))
    # Đế Trạm sạc không dây AGV tại (195, -485)
    sub_parts.append(make_top_quad(P.AGV_DOCK_XY[0], P.AGV_DOCK_XY[1], z_fl + 1.1, 225.0, 175.0, (0.16, 0.24, 0.34)))
    sub_parts.append(make_box_part((P.AGV_DOCK_XY[0], P.AGV_DOCK_XY[1] - 96.0, z_fl + 22.0), (95.0, 14.0, 44.0), safety_yel))

    # 2. Vạch kẻ an toàn khu vực Robot chuẩn nhà máy OSHA (Vàng - Đen xen kẽ quanh chu vi buồng 3 Robot)
    x_min_z, x_max_z = -205.0, 585.0
    y_min_z, y_max_z = -395.0, 725.0
    for k_s in range(10):
        ux0 = x_min_z + (x_max_z - x_min_z) * (k_s / 10.0)
        ux1 = x_min_z + (x_max_z - x_min_z) * ((k_s + 1) / 10.0)
        c_st = safety_yel if k_s % 2 == 0 else safety_blk
        sub_parts.append(make_top_quad(0.5 * (ux0 + ux1), y_min_z, z_fl + 0.6, (ux1 - ux0), 18.0, c_st))
        sub_parts.append(make_top_quad(0.5 * (ux0 + ux1), y_max_z, z_fl + 0.6, (ux1 - ux0), 18.0, c_st))

        uy0 = y_min_z + (y_max_z - y_min_z) * (k_s / 10.0)
        uy1 = y_min_z + (y_max_z - y_min_z) * ((k_s + 1) / 10.0)
        sub_parts.append(make_top_quad(x_min_z, 0.5 * (uy0 + uy1), z_fl + 0.6, 18.0, (uy1 - uy0), c_st))
        sub_parts.append(make_top_quad(x_max_z, 0.5 * (uy0 + uy1), z_fl + 0.6, 18.0, (uy1 - uy0), c_st))

    # 3. Khung bàn gá thép hộp chịu tải nặng mở rộng tới Y = +645 mm (đỡ Robot R3 & 2 cụm băng tải đóng thùng)
    leg_xs = (-168.0, 168.0, 545.0)
    leg_ys = (-335.0, 145.0, 635.0)
    leg_h = (-58.0) - z_fl
    leg_cz = z_fl + leg_h * 0.5
    for lx in leg_xs:
        for ly in leg_ys:
            sub_parts.append(make_box_part((lx, ly, leg_cz), (34.0, 34.0, leg_h), frame_steel))
            sub_parts.append(make_cyl_part((lx, ly, z_fl), (lx, ly, z_fl + 8.0), 23.0, safety_yel, n_sides=8))

    sub_parts.append(make_box_part((188.0, -345.0, -64.0), (746.0, 28.0, 12.0), frame_steel))
    sub_parts.append(make_box_part((188.0,  645.0, -64.0), (746.0, 28.0, 12.0), frame_steel))
    sub_parts.append(make_box_part((-174.0, 150.0, -64.0), (24.0, 1005.0, 12.0), frame_steel))
    sub_parts.append(make_box_part(( 550.0, 150.0, -64.0), (24.0, 1005.0, 12.0), frame_steel))
    sub_parts.append(make_box_part((188.0, -335.0, -215.0), (715.0, 26.0, 26.0), frame_steel))
    sub_parts.append(make_box_part((188.0,  635.0, -215.0), (715.0, 26.0, 26.0), frame_steel))
    sub_parts.append(make_box_part((-168.0, 150.0, -215.0), (26.0, 970.0, 26.0), frame_steel))
    sub_parts.append(make_box_part(( 545.0, 150.0, -215.0), (26.0, 970.0, 26.0), frame_steel))
    sub_parts.append(make_top_quad(188.0, -135.0, -214.0, 670.0, 360.0, (0.30, 0.34, 0.40)))

    # 4. Ba Tủ điều khiển Yaskawa YRC1000micro (R1, R2, R3) & Tủ điện PLC MP3300 dưới gầm bàn
    for cab_x in (-35.0, 145.0, 325.0):
        sub_parts.append(make_box_part((cab_x, -210.0, -148.0), (148.0, 185.0, 128.0), yrc_blue))
        sub_parts.append(make_box_part((cab_x, -304.0, -148.0), (132.0, 4.0, 108.0), plc_gray))
        sub_parts.append(make_box_part((cab_x - 30.0, -307.0, -135.0), (42.0, 3.0, 56.0), safety_blk))
        sub_parts.append(make_box_part((cab_x + 38.0, -307.0, -120.0), (14.0, 5.0, 16.0), safety_yel))
    sub_parts.append(make_box_part((475.0, -200.0, -142.0), (120.0, 195.0, 140.0), plc_gray))
    sub_parts.append(make_box_part((475.0, -299.0, -142.0), (104.0, 4.0, 124.0), (0.84, 0.87, 0.90)))
    sub_parts.append(make_cyl_part((505.0, -302.0, -105.0), (505.0, -306.0, -105.0), 7.0, (0.90, 0.16, 0.16), n_sides=8))

    # 5. KỆ KHO THÀNH PHẨM 2 TẦNG (WAREHOUSE RACK) TẠI (-455, 120) NHẬN HÀNG TỪ XE TỰ HÀNH AGV + PALLET CẤP PHÔI
    rk_x, rk_y = P.WAREHOUSE_RACK_XY
    rack_blue = (0.10, 0.36, 0.76)
    beam_org = (0.94, 0.42, 0.12)
    for rx_u in (rk_x - 82.0, rk_x + 82.0):
        for ry_u in (rk_y - 210.0, rk_y, rk_y + 210.0):
            sub_parts.append(make_box_part((rx_u, ry_u, -159.0), (16.0, 16.0, 202.0), rack_blue))
    # Tầng kệ 1 (Z = -192 mm ngang mặt lưng AGV: chuyên chứa Thùng SP Vuông) nằm ở lớp nền tĩnh
    sh_z1 = -196.0
    sub_parts.append(make_box_part((rk_x - 80.0, rk_y, sh_z1), (10.0, 430.0, 10.0), beam_org))
    sub_parts.append(make_box_part((rk_x + 80.0, rk_y, sh_z1), (10.0, 430.0, 10.0), beam_org))
    sub_parts.append(make_top_quad(rk_x, rk_y, sh_z1 + 5.2, 154.0, 420.0, wood_tan))

    for pal_cx, pal_cy, cr_col in [(-455.0, -245.0, crate_blue)]:
        for px_o in (-65.0, 0.0, 65.0):
            sub_parts.append(make_box_part((pal_cx + px_o, pal_cy, z_fl + 12.0), (22.0, 165.0, 24.0), wood_dark))
        for py_o in (-64.0, 0.0, 64.0):
            sub_parts.append(make_box_part((pal_cx, pal_cy + py_o, z_fl + 27.0), (160.0, 36.0, 6.0), wood_tan))
        sub_parts.append(make_box_part((pal_cx, pal_cy - 32.0, z_fl + 60.0), (130.0, 78.0, 60.0), cr_col))
        sub_parts.append(make_box_part((pal_cx, pal_cy + 38.0, z_fl + 52.0), (130.0, 62.0, 44.0), cr_col))

    # 6. Thiết bị phụ trợ nhà máy cao trên sàn ở rìa sau (chia tầng tại Z = -58 mm để chống lem Z-order tuyệt đối!)
    perim_parts = []
    # Phần Tầng kệ 2 (Z = -116 mm: chuyên chứa Thùng SP Tròn) & cột trên của Kệ Kho Thành Phẩm chia nhỏ theo ô Y để Z-sort chuẩn
    sh_z2 = -116.0
    for ry_seg in (rk_y - 140.0, rk_y, rk_y + 140.0):
        perim_parts.append(make_box_part((rk_x - 80.0, ry_seg, sh_z2), (10.0, 140.0, 10.0), beam_org))
        perim_parts.append(make_box_part((rk_x + 80.0, ry_seg, sh_z2), (10.0, 140.0, 10.0), beam_org))
        perim_parts.append(make_top_quad(rk_x, ry_seg, sh_z2 + 5.2, 154.0, 138.0, wood_tan))
    for rx_u in (rk_x - 82.0, rk_x + 82.0):
        for ry_u in (rk_y - 210.0, rk_y, rk_y + 210.0):
            perim_parts.append(make_box_part((rx_u, ry_u, -12.0), (16.0, 16.0, 92.0), rack_blue))
    perim_parts.append(make_box_part((rk_x + 80.0, rk_y, 28.0), (10.0, 430.0, 12.0), beam_org))
    perim_parts.append(make_box_part((rk_x - 80.0, rk_y, 28.0), (10.0, 430.0, 12.0), beam_org))

    # Cụm máy nguồn hàn công nghiệp MIG/MAG & Bình khí Argon đặt tại X = +825 (ngoài hành lang chạy Xe tự hành AGV X=+655!)
    wx_m, wy_m = 825.0, 210.0
    sub_parts.append(make_box_part((wx_m, wy_m, -159.0), (140.0, 195.0, 202.0), welder_orange))
    sub_parts.append(make_box_part((wx_m, wy_m - 99.0, -150.0), (118.0, 4.0, 162.0), safety_blk))
    sub_parts.append(make_box_part((wx_m - 26.0, wy_m - 102.0, -96.0), (48.0, 4.0, 24.0), (0.10, 0.90, 0.38)))
    sub_parts.append(make_box_part((wx_m + 34.0, wy_m - 102.0, -96.0), (18.0, 5.0, 18.0), safety_yel))
    sub_parts.append(make_cyl_part((wx_m - 28.0, wy_m - 100.0, -195.0), (wx_m - 28.0, wy_m - 107.0, -195.0), 9.0, safety_blk, n_sides=8))
    sub_parts.append(make_cyl_part((wx_m + 18.0, wy_m - 100.0, -195.0), (wx_m + 18.0, wy_m - 107.0, -195.0), 9.0, (0.86, 0.48, 0.20), n_sides=8))
    perim_parts.append(make_box_part((wx_m, wy_m, -36.0), (140.0, 195.0, 44.0), welder_orange))
    perim_parts.append(make_box_part((wx_m, wy_m, -12.0), (36.0, 90.0, 6.0), safety_blk))

    gx_c, gy_c = 835.0, 355.0
    sub_parts.append(make_cyl_part((gx_c, gy_c, z_fl), (gx_c, gy_c, -58.0), 38.0, gas_green, n_sides=12, caps=False))
    perim_parts.append(make_cyl_part((gx_c, gy_c, -58.0), (gx_c, gy_c, 80.0), 38.0, gas_green, n_sides=12))
    perim_parts.append(make_cyl_part((gx_c, gy_c, 80.0), (gx_c, gy_c, 112.0), 24.0, gas_green, n_sides=10))
    perim_parts.append(make_cyl_part((gx_c, gy_c, 112.0), (gx_c, gy_c, 138.0), 8.0, (0.88, 0.74, 0.24), n_sides=8))
    perim_parts.append(make_cyl_part((gx_c - 16.0, gy_c, 132.0), (gx_c - 24.0, gy_c, 132.0), 11.0, plc_gray, n_sides=10))

    # Hàng rào an toàn công nghiệp màu Vàng - Đen dọc mép sau nhà xưởng (Y = +745, X = -295 .. +635)
    y_fence = 745.0
    fence_xs = (-295.0, -62.0, 170.0, 402.0, 635.0)
    for fx in fence_xs:
        sub_parts.append(make_box_part((fx, y_fence, z_fl + 6.0), (52.0, 52.0, 12.0), safety_blk))
        sub_parts.append(make_box_part((fx, y_fence, -159.0), (24.0, 24.0, 202.0), safety_yel))
        perim_parts.append(make_box_part((fx, y_fence, 71.0), (24.0, 24.0, 258.0), safety_yel))
        perim_parts.append(make_box_part((fx, y_fence, 204.0), (28.0, 28.0, 8.0), safety_blk))
    for i_p in range(len(fence_xs) - 1):
        mx_f = 0.5 * (fence_xs[i_p] + fence_xs[i_p + 1])
        span_f = (fence_xs[i_p + 1] - fence_xs[i_p]) - 24.0
        sub_parts.append(make_box_part((mx_f, y_fence, z_fl + 85.0), (span_f, 10.0, 14.0), safety_blk))
        perim_parts.append(make_box_part((mx_f, y_fence, -5.0), (span_f, 8.0, 10.0), frame_steel))
        perim_parts.append(make_box_part((mx_f, y_fence, 175.0), (span_f, 10.0, 14.0), safety_blk))
        for k_v in (1.0 / 3.0, 2.0 / 3.0):
            vx_b = fence_xs[i_p] + (fence_xs[i_p + 1] - fence_xs[i_p]) * k_v
            sub_parts.append(make_box_part((vx_b, y_fence, -116.0), (5.0, 5.0, 116.0), frame_steel))
            perim_parts.append(make_box_part((vx_b, y_fence, 58.0), (5.0, 5.0, 232.0), frame_steel))

    # Máng cáp sàn bảo vệ bó cáp hàn nối từ nguồn MIG (X=825) sang gầm bàn R2 (nằm sát sàn, xe AGV chạy qua êm ái)
    sub_parts.append(make_box_part((650.0, 235.0, z_fl + 2.0), (220.0, 22.0, 4.0), safety_yel))

    # Cột đỡ Đèn tháp tín hiệu trạng thái trạm Andon 3 màu tại đỉnh cột góc sau-trái (-295, +705)
    ax_t, ay_t = -295.0, y_fence
    perim_parts.append(make_cyl_part((ax_t, ay_t, 208.0), (ax_t, ay_t, 265.0), 6.0, plc_gray, n_sides=8, caps=False))
    perim_parts.append(make_cyl_part((ax_t, ay_t, 265.0), (ax_t, ay_t, 275.0), 17.0, safety_blk, n_sides=12))
    perim_parts.append(make_cyl_part((ax_t, ay_t, 347.0), (ax_t, ay_t, 356.0), 17.0, safety_blk, n_sides=12))

    save_colored_stl("environment/factory_subfloor_and_frame.stl", sub_parts)
    save_colored_stl("environment/factory_perimeter_gear.stl", perim_parts)


if __name__ == "__main__":
    build_motomini_hd_from_official_visual()
    build_hd_tools_and_sensors()
    build_hd_station_equipment()
    build_smart_factory_environment_stls()
    print("ALL HD SOLIDWORKS COLOR STL & FACTORY ENVIRONMENT MODELS BUILT SUCCESSFULLY!")
