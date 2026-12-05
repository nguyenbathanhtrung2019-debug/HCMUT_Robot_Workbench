#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scene.py — Bộ lắp ráp cảnh 3D chuẩn SolidWorks Color Binary `.stl` cho Dây chuyền Nhà máy Thông minh khép kín:
- 3 Robot Yaskawa Motoman MotoMINI (`R1`: Cấp phôi rỗng | `R2`: Viền mí nắp MOVL/MOVC | `R3`: Phân loại OK/NG & Đóng 2 Thùng).
- Ổ cấp nắp hộp tự động (`lid_magazine_feeder.stl`) & Cụm Gantry B1–C1 dập lắp nắp lên thân rỗng trên Mâm xoay A1.
- Cụm Camera AI Kiểm tra Ngoại quan (`vision_camera_ai.stl`) + Thùng Phế phẩm Đỏ (`reject_bin_ng.stl`).
- Xe tự hành AGV/AMR (`agv_amr_robot.stl`) chạy dọc Line từ xanh Cyan chở thùng đầy về Kệ Kho Thành Phẩm 2 tầng.
"""

import math
import os
import numpy as np
from .widgets import MeshPart, make_box_part, make_cyl_part
from .mathx import tf, roty, rotz, tinv
from .kin import MotoMini6DOF
from .stl_loader import load_stl_as_meshpart
from . import plant as P

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL_DIR = os.path.join(ROOT_DIR, "models", "stl")


def _compute_motomini_urdf_to_dh_transforms():
    """
    Tính 7 ma trận hằng `M_0 .. M_6` chuyển hệ tọa độ gốc CAD URDF (`motomini_macro.xacro`)
    sang hệ tọa độ khâu DH `T_0 .. T_6` của `MotoMini6DOF` với sai số 0.000000 mm tại mọi góc khớp!
    """
    ref_rob = MotoMini6DOF()
    Ts0 = ref_rob.forward_kinematics([0.0] * 6, in_world=False)[:7]
    Us0 = [
        np.eye(4),
        tf(None, [0.0, 0.0, 103.0]),
        tf(None, [20.0, 0.0, 103.0]),
        tf(None, [20.0, 0.0, 268.0]),
        tf(None, [185.0, 0.0, 268.0]),
        tf(roty(math.pi), [185.0, 0.0, 268.0]),
        tf(roty(math.pi), [185.0, 0.0, 268.0]),
    ]
    return [tinv(T_i) @ U_i for T_i, U_i in zip(Ts0, Us0)]


MOTOMINI_LINK_TRANSFORMS = _compute_motomini_urdf_to_dh_transforms()


class MotoMiniMeshRig:
    """Bộ khung cánh tay Yaskawa MotoMINI nạp từ 7 file CAD `.stl` độ nét cao đa vật liệu + dụng cụ `.stl`."""

    LINK_FILES = (
        "base_link.stl",
        "link_1.stl",
        "link_2.stl",
        "link_3.stl",
        "link_4.stl",
        "link_5.stl",
        "link_6.stl",
    )

    def __init__(self, body_rgb=(0.09, 0.36, 0.82), high_detail_visual: bool = False):
        self.body_rgb = np.asarray(body_rgb, dtype=np.float32)
        self.links = []
        self.loaded_stl_paths = []
        self.reload_robot_stls(high_detail_visual=high_detail_visual)
        self._load_tool_stls()

    def _tint_blue_casting_faces(self, mesh: MeshPart) -> MeshPart:
        """Giữ nguyên nắp bạc Harmonic, hộp cáp đen và bích thép; tinh chỉnh sắc xanh Yaskawa riêng cho R1/R2/R3."""
        if len(mesh.base_rgb) == 0:
            return mesh
        cols = mesh.base_rgb.copy()
        blue_mask = (cols[:, 2] > 0.60) & (cols[:, 2] > cols[:, 0] * 1.8)
        if np.any(blue_mask):
            scale_rgb = self.body_rgb / np.array([0.09, 0.36, 0.82], dtype=np.float32)
            cols[blue_mask] = np.clip(cols[blue_mask] * scale_rgb[None, :], 0.0, 1.0)
        return MeshPart(mesh.verts_local, mesh.normals_local, cols)

    def reload_robot_stls(self, high_detail_visual: bool = False):
        hd_folder = os.path.join(STL_DIR, "motomini_hd")
        vis_folder = os.path.join(STL_DIR, "motomini_visual")
        col_folder = os.path.join(STL_DIR, "motomini_collision")

        if high_detail_visual and os.path.isdir(vis_folder):
            folder = vis_folder
            unit_scale = 1000.0
            max_tris_cfg = [520, 440, 520, 360, 520, 420, 180]
            merge_q = False
        elif os.path.isdir(hd_folder):
            folder = hd_folder
            unit_scale = 1.0
            max_tris_cfg = [None] * 7
            merge_q = True
        else:
            folder = col_folder
            unit_scale = 1000.0
            max_tris_cfg = [None] * 7
            merge_q = True

        flange_rgb = (0.24, 0.27, 0.32)
        self.links = []
        self.loaded_stl_paths = []

        for idx, (fname, mt, M_i) in enumerate(zip(self.LINK_FILES, max_tris_cfg, MOTOMINI_LINK_TRANSFORMS)):
            fpath = os.path.join(folder, fname)
            self.loaded_stl_paths.append(fpath)
            fallback_c = flange_rgb if idx == 6 else tuple(self.body_rgb.tolist())
            z_clip = -34.0 if idx == 0 else None
            mesh_local = load_stl_as_meshpart(
                fpath, rgb=fallback_c, use_file_colors=True, scale=unit_scale,
                z_clip_min=z_clip, merge_quads=merge_q, max_tris=mt
            )
            if folder == vis_folder:
                c_arr = mesh_local.base_rgb.copy()
                ctrs = mesh_local.verts_local.mean(axis=1)
                nrms = mesh_local.normals_local
                silver = np.array([0.84, 0.87, 0.91], dtype=np.float32)
                dark = np.array([0.16, 0.18, 0.22], dtype=np.float32)
                if idx == 0:
                    c_arr[ctrs[:, 0] < -92.0] = dark
                elif idx == 1:
                    c_arr[(np.abs(ctrs[:, 1]) > 49.0) & (np.abs(nrms[:, 1]) > 0.68)] = silver
                elif idx == 2:
                    c_arr[((ctrs[:, 1] < -64.0) | (ctrs[:, 1] > 49.0)) & (np.abs(nrms[:, 1]) > 0.68)] = silver
                elif idx == 3:
                    c_arr[ctrs[:, 0] < -48.0] = dark
                    c_arr[(np.abs(ctrs[:, 1]) > 37.0) & (np.abs(nrms[:, 1]) > 0.72)] = silver
                elif idx == 4:
                    c_arr[ctrs[:, 0] < -130.0] = dark
                elif idx == 5:
                    c_arr[(np.abs(ctrs[:, 1]) > 23.5) & (np.abs(nrms[:, 1]) > 0.68)] = silver
                mesh_local = MeshPart(mesh_local.verts_local, mesh_local.normals_local, c_arr)

            mesh = self._tint_blue_casting_faces(mesh_local).transformed(M_i)
            if idx == 0:
                riser_parts = [
                    make_box_part((-48.0, 0.0, -38.5), (220.0, 126.0, 7.0), (0.83, 0.86, 0.90)),
                    make_box_part((-48.0, 0.0, -34.5), (208.0, 114.0, 1.4), (0.18, 0.20, 0.24)),
                ]
                for bx_m in (-144.0, 48.0):
                    for by_m in (-52.0, 52.0):
                        riser_parts.append(make_cyl_part((bx_m, by_m, -35.0), (bx_m, by_m, -31.5), 4.2, (0.22, 0.25, 0.30), n_sides=6))
                mesh = MeshPart.concat(riser_parts + [mesh])
            self.links.append(mesh)

    def _load_tool_stls(self):
        t_dir = os.path.join(STL_DIR, "tools")
        self.tool_gripper_open = load_stl_as_meshpart(
            os.path.join(t_dir, "tool_parallel_gripper_open.stl"), rgb=(0.20, 0.23, 0.28), use_file_colors=True, scale=1.0
        )
        self.tool_gripper_closed = load_stl_as_meshpart(
            os.path.join(t_dir, "tool_parallel_gripper_closed.stl"), rgb=(0.20, 0.23, 0.28), use_file_colors=True, scale=1.0
        )
        mag_off_p = os.path.join(t_dir, "tool_electromagnet_off.stl")
        mag_on_p = os.path.join(t_dir, "tool_electromagnet_on.stl")
        if not os.path.isfile(mag_off_p):
            mag_off_p = os.path.join(t_dir, "tool_electromagnet.stl")
            mag_on_p = mag_off_p
        self.tool_magnet_off = load_stl_as_meshpart(mag_off_p, rgb=(0.26, 0.29, 0.35), use_file_colors=True, scale=1.0)
        self.tool_magnet_on = load_stl_as_meshpart(mag_on_p, rgb=(0.92, 0.22, 0.18), use_file_colors=True, scale=1.0)

        torch_p = os.path.join(t_dir, "tool_welding_torch.stl")
        self.tool_welder_off = load_stl_as_meshpart(torch_p, rgb=(0.84, 0.48, 0.20), use_file_colors=True, scale=1.0)
        c_on = self.tool_welder_off.base_rgb.copy()
        z_ctrs = self.tool_welder_off.verts_local.mean(axis=1)[:, 2]
        c_on[z_ctrs > 52.0] = np.array([1.0, 0.78, 0.18], dtype=np.float32)
        self.tool_welder_on = MeshPart(self.tool_welder_off.verts_local, self.tool_welder_off.normals_local, c_on)

    def build_posed(self, robot: MotoMini6DOF, q_deg, tool_type="gripper", tool_active=False):
        frames = robot.forward_kinematics(q_deg, in_world=True)
        T6, T_tcp = frames[6], frames[7]

        if tool_type == "gripper":
            t_mesh = self.tool_gripper_closed if tool_active else self.tool_gripper_open
        elif tool_type == "magnet":
            t_mesh = self.tool_magnet_on if tool_active else self.tool_magnet_off
        else:
            t_mesh = self.tool_welder_on if tool_active else self.tool_welder_off

        parts = [lk.transformed(frames[i]) for i, lk in enumerate(self.links)]
        parts.append(t_mesh.transformed(T6))
        return parts, T_tcp


class StationMeshLibrary:
    """Thư viện toàn bộ mô hình CAD `.stl` của trạm 3 Robot, Gantry Lắp nắp, Thùng NG & Xe tự hành AGV."""

    def __init__(self):
        self.high_detail_stl = False
        self.custom_parts = []
        self.r1_rig = MotoMiniMeshRig(body_rgb=(0.06, 0.52, 0.56), high_detail_visual=False)
        self.r2_rig = MotoMiniMeshRig(body_rgb=(0.82, 0.45, 0.08), high_detail_visual=False)
        self.r3_rig = MotoMiniMeshRig(body_rgb=(0.24, 0.34, 0.68), high_detail_visual=False)
        (
            self.bg_base_station,
            self.bg_with_factory,
            self.static_station,
            self.fg_with_factory,
        ) = self._load_static_station_and_factory_from_stl()
        self.turntable_local = self._load_turntable_from_stl()
        self.gantry_carriage_b_local, self.gantry_actuators_c_local = self._load_gantry_moving_from_stl()
        self.carton_sq_local, self.carton_cyl_local = self._load_shipping_cartons_from_stl()
        self.agv_local = self._load_agv_from_stl()
        self.workpiece_templates, self.lid_only_templates = self._load_workpieces_from_stl()
        self.sensor_led_meshes = self._make_sensor_led_meshes()
        self.andon_lamp_meshes = self._make_andon_lamp_meshes()

    def get_bg_static(self, show_factory: bool = True) -> MeshPart:
        return self.bg_with_factory if show_factory else self.bg_base_station

    def get_fg_static(self, show_factory: bool = True) -> MeshPart:
        return self.fg_with_factory if show_factory else self.static_station

    def set_stl_detail_level(self, high_detail: bool):
        self.high_detail_stl = bool(high_detail)
        self.r1_rig.reload_robot_stls(high_detail_visual=self.high_detail_stl)
        self.r2_rig.reload_robot_stls(high_detail_visual=self.high_detail_stl)
        self.r3_rig.reload_robot_stls(high_detail_visual=self.high_detail_stl)

    def add_custom_stl(self, filepath: str, pos_xyz=(95.0, -140.0, -42.0), scale: float = None, rgb=(0.35, 0.60, 0.85)):
        """Cho phép người dùng nạp trực tiếp bất kỳ file `.stl` SolidWorks nào vào cảnh 3D."""
        mp = load_stl_as_meshpart(filepath, rgb=rgb, use_file_colors=True, scale=scale, offset_xyz=pos_xyz, max_tris=500)
        self.custom_parts.append((os.path.basename(filepath), filepath, mp))
        return len(mp.verts_local)

    def list_loaded_stl_inventory(self):
        items = []
        for root_d, _dirs, files in os.walk(STL_DIR):
            for fn in sorted(files):
                if fn.lower().endswith(".stl"):
                    full = os.path.join(root_d, fn)
                    rel = os.path.relpath(full, STL_DIR)
                    sz_kb = os.path.getsize(full) / 1024.0
                    items.append((rel, f"{sz_kb:.1f} KB", full))
        return items

    def _build_workshop_walls_and_pillars(self) -> MeshPart:
        """Dựng 2 bức tường nhà xưởng (góc L phía sau & bên trái), chân tường OSHA, cột thép H và cửa sổ xưởng."""
        parts = []
        z0 = -266.0  # Cao độ sàn nhà xưởng
        wall_h = 640.0
        wall_t = 24.0

        c_plinth = (0.24, 0.28, 0.34)      # Chân tường bê tông xám đậm
        c_wall = (0.32, 0.39, 0.48)        # Vách panel tôn công nghiệp xanh xám
        c_trim = (0.92, 0.75, 0.14)        # Chỉ vàng an toàn chân tường
        c_pillar = (0.16, 0.22, 0.30)      # Cột thép kết cấu chữ H
        c_glass = (0.48, 0.72, 0.88)       # Cửa sổ kính lấy sáng nhà xưởng
        c_board = (0.11, 0.24, 0.42)       # Bảng tên xưởng xanh Yaskawa

        # --- TƯỜNG SAU (song song trục Y tại X = -560, kéo dài Y từ -620 đến +880) ---
        wy_center, wy_len = 130.0, 1500.0
        wx_back = -560.0
        parts.append(make_box_part((wx_back, wy_center, z0 + 55.0), (wall_t + 6.0, wy_len, 110.0), c_plinth))
        parts.append(make_box_part((wx_back + 14.0, wy_center, z0 + 114.0), (4.0, wy_len, 10.0), c_trim))
        parts.append(make_box_part((wx_back, wy_center, z0 + 375.0), (wall_t, wy_len, 530.0), c_wall))

        # Cửa sổ kính lấy sáng trên tường sau
        for wy_win in (-320.0, 130.0, 580.0):
            parts.append(make_box_part((wx_back + 13.0, wy_win, z0 + 440.0), (4.0, 260.0, 140.0), c_glass))
            parts.append(make_box_part((wx_back + 14.0, wy_win, z0 + 512.0), (6.0, 268.0, 8.0), c_pillar))
            parts.append(make_box_part((wx_back + 14.0, wy_win, z0 + 368.0), (6.0, 268.0, 8.0), c_pillar))

        # Bảng hiệu xưởng trên tường sau
        parts.append(make_box_part((wx_back + 15.0, 130.0, z0 + 255.0), (6.0, 420.0, 62.0), c_board))
        parts.append(make_box_part((wx_back + 17.0, 130.0, z0 + 288.0), (6.0, 428.0, 5.0), c_trim))

        # --- TƯỜNG CẠNH TRÁI (song song trục X tại Y = -620, kéo dài X từ -560 đến +820) ---
        wx_center, wx_len = 130.0, 1380.0
        wy_left = -620.0
        parts.append(make_box_part((wx_center, wy_left, z0 + 55.0), (wx_len, wall_t + 6.0, 110.0), c_plinth))
        parts.append(make_box_part((wx_center, wy_left + 14.0, z0 + 114.0), (wx_len, 4.0, 10.0), c_trim))
        parts.append(make_box_part((wx_center, wy_left, z0 + 375.0), (wx_len, wall_t, 530.0), c_wall))

        for wx_win in (-240.0, 160.0, 560.0):
            parts.append(make_box_part((wx_win, wy_left + 13.0, z0 + 440.0), (240.0, 4.0, 140.0), c_glass))
            parts.append(make_box_part((wx_win, wy_left + 14.0, z0 + 512.0), (248.0, 6.0, 8.0), c_pillar))
            parts.append(make_box_part((wx_win, wy_left + 14.0, z0 + 368.0), (248.0, 6.0, 8.0), c_pillar))

        # --- HỆ CỘT THÉP CHỮ H & DẦM MÁI NHÀ XƯỞNG ---
        for py in (-610.0, -120.0, 380.0, 870.0):
            parts.append(make_box_part((wx_back + 16.0, py, z0 + wall_h * 0.5), (34.0, 34.0, wall_h), c_pillar))
        for px in (-100.0, 360.0, 810.0):
            parts.append(make_box_part((px, wy_left + 16.0, z0 + wall_h * 0.5), (34.0, 34.0, wall_h), c_pillar))

        # Dầm kèo mái chạy dọc đỉnh 2 bức tường
        parts.append(make_box_part((wx_back + 14.0, wy_center, z0 + wall_h + 14.0), (42.0, wy_len + 20.0, 28.0), c_pillar))
        parts.append(make_box_part((wx_center, wy_left + 14.0, z0 + wall_h + 14.0), (wx_len + 20.0, 42.0, 28.0), c_pillar))

        return MeshPart.concat(parts)

    def _load_static_station_and_factory_from_stl(self):
        bg_parts = []
        fg_parts = []
        eq_dir = os.path.join(STL_DIR, "equipment")
        sn_dir = os.path.join(STL_DIR, "sensors")
        env_dir = os.path.join(STL_DIR, "environment")

        # 1. Tầng mặt bàn xanh thép công nghiệp (tông màu giống MotoLab ảnh 3) + viền line vàng
        table_blue = (0.17, 0.30, 0.45)
        stripe_yel = (0.92, 0.78, 0.16)
        bg_parts.append(make_box_part((-14.0, 150.0, -50.0), (342.0, 1020.0, 16.0), table_blue))
        bg_parts.append(make_box_part((416.0, 150.0, -50.0), (288.0, 1020.0, 16.0), table_blue))
        bg_parts.append(make_box_part((215.0, -304.0, -50.0), (116.0, 112.0, 16.0), table_blue))
        bg_parts.append(make_box_part((215.0,  542.0, -50.0), (116.0, 236.0, 16.0), table_blue))
        # Dải vạch vàng chỉ giới an toàn trên mặt bàn
        bg_parts.append(make_box_part((-172.0, 150.0, -41.6), (8.0, 1004.0, 0.8), stripe_yel))
        bg_parts.append(make_box_part(( 548.0, 150.0, -41.6), (8.0, 1004.0, 0.8), stripe_yel))
        bg_parts.append(make_box_part(( 188.0,-348.0, -41.6), (728.0,   8.0, 0.8), stripe_yel))
        bg_parts.append(make_box_part(( 188.0, 648.0, -41.6), (728.0,   8.0, 0.8), stripe_yel))

        bg_parts.append(load_stl_as_meshpart(os.path.join(eq_dir, "conveyor_frame.stl"), use_file_colors=True, scale=1.0))
        bg_parts.append(load_stl_as_meshpart(os.path.join(eq_dir, "conveyor_belt_pvc.stl"), use_file_colors=True, scale=1.0))
        bg_parts.append(load_stl_as_meshpart(
            os.path.join(eq_dir, "ac_gearmotor_3phase.stl"),
            use_file_colors=True, scale=1.0, offset_xyz=(288.0, 362.0, -18.0)
        ))
        # 2 Dàn băng tải con lăn xuất Thùng Hộp Thiếc (Trái) & Thùng Lon Đồ Hộp (Phải)
        roller_p = os.path.join(eq_dir, "outfeed_roller_conveyor.stl")
        if os.path.isfile(roller_p):
            bg_parts.append(load_stl_as_meshpart(roller_p, use_file_colors=True, scale=1.0, offset_xyz=(-28.0, P.BOX_SQ_HOME_XY[1], 0.0)))
            bg_parts.append(load_stl_as_meshpart(roller_p, use_file_colors=True, scale=1.0, offset_xyz=( 454.0, P.BOX_CYL_HOME_XY[1], 0.0)))

        # Thùng Phế phẩm Đỏ (NG / REJECT BIN) đặt tại (86, 402)
        ng_bin_p = os.path.join(eq_dir, "reject_bin_ng.stl")
        if os.path.isfile(ng_bin_p):
            bg_parts.append(load_stl_as_meshpart(
                ng_bin_p, use_file_colors=True, scale=1.0, offset_xyz=(P.REJECT_BIN_XY[0], P.REJECT_BIN_XY[1], 0.0)
            ))

        bg_parts.append(load_stl_as_meshpart(os.path.join(eq_dir, "palette_fixture.stl"), use_file_colors=True, scale=1.0))
        bg_parts.append(load_stl_as_meshpart(
            os.path.join(eq_dir, "turntable_base_a1.stl"),
            use_file_colors=True, scale=1.0, offset_xyz=(P.TT_X, P.TT_Y, 0.0)
        ))

        # 2. Phần khung cao Z > 0 trên bàn (Cầu trục Hiwin B1-C1, Ổ cấp nắp Gantry, Cọc cảm biến & Camera AI)
        fg_parts.append(load_stl_as_meshpart(os.path.join(eq_dir, "gantry_bridge_frame.stl"), use_file_colors=True, scale=1.0))

        lid_mag_p = os.path.join(eq_dir, "lid_magazine_feeder.stl")
        if os.path.isfile(lid_mag_p):
            fg_parts.append(load_stl_as_meshpart(
                lid_mag_p, use_file_colors=True, scale=1.0, offset_xyz=(P.LID_MAG_XY[0], P.LID_MAG_XY[1], 0.0)
            ))

        vis_cam_p = os.path.join(sn_dir, "vision_camera_ai.stl")
        if os.path.isfile(vis_cam_p):
            fg_parts.append(load_stl_as_meshpart(vis_cam_p, use_file_colors=True, scale=1.0))

        emitter_tpl = load_stl_as_meshpart(os.path.join(sn_dir, "sensor_photoelectric_emitter.stl"), use_file_colors=True, scale=1.0)
        receiver_tpl = load_stl_as_meshpart(os.path.join(sn_dir, "sensor_photoelectric_receiver.stl"), use_file_colors=True, scale=1.0)
        for y_gate in (P.Y_DROP, P.Y_CONV_PICK, P.Y_WELD, P.Y_EXIT):
            fg_parts.append(emitter_tpl.transformed(tf(None, [156.0, y_gate, 0.0])))
            fg_parts.append(receiver_tpl.transformed(tf(None, [274.0, y_gate, 0.0])))

        fg_parts.append(emitter_tpl.transformed(tf(rotz(math.pi * 0.5), [25.0, -307.0, -16.0])))

        prox_tpl = load_stl_as_meshpart(os.path.join(sn_dir, "sensor_proximity_m12.stl"), use_file_colors=True, scale=1.0)
        fg_parts.append(prox_tpl.transformed(tf(None, [P.TT_X, P.TT_Y - P.TT_RADIUS - 12.0, -8.0])))
        fg_parts.append(prox_tpl.transformed(tf(rotz(-math.pi * 0.5), [P.TT_X - P.TT_RADIUS - 12.0, P.TT_Y, -8.0])))
        fg_parts.append(prox_tpl.transformed(tf(None, [120.0, P.GANTRY_BEAM_Y - 18.0, P.GANTRY_BEAM_Z - 14.0])))

        bg_cell = MeshPart.concat(bg_parts)
        fg_cell = MeshPart.concat(fg_parts)

        # 3. Môi trường Nhà máy Công nghiệp (sàn, hàng rào chu vi & 2 bức tường góc L phía sau trạm)
        walls_mesh = self._build_workshop_walls_and_pillars()
        subfloor_p = os.path.join(env_dir, "factory_subfloor_and_frame.stl")
        perim_p = os.path.join(env_dir, "factory_perimeter_gear.stl")
        if os.path.isfile(subfloor_p) and os.path.isfile(perim_p):
            fac_sub = load_stl_as_meshpart(subfloor_p, use_file_colors=True, scale=1.0)
            fac_perim = load_stl_as_meshpart(perim_p, use_file_colors=True, scale=1.0)
            bg_fac = MeshPart.concat([fac_sub, walls_mesh, bg_cell])
            fg_fac = MeshPart.concat([fac_perim, fg_cell])
        else:
            bg_fac = MeshPart.concat([walls_mesh, bg_cell])
            fg_fac = fg_cell

        return bg_cell, bg_fac, fg_cell, fg_fac

    @staticmethod
    def _load_shipping_cartons_from_stl():
        eq_dir = os.path.join(STL_DIR, "equipment")
        sq_p = os.path.join(eq_dir, "shipping_carton_square.stl")
        rd_p = os.path.join(eq_dir, "shipping_carton_round.stl")
        c_sq = load_stl_as_meshpart(sq_p, use_file_colors=True, scale=1.0)
        c_rd = load_stl_as_meshpart(rd_p, use_file_colors=True, scale=1.0)
        return c_sq, c_rd

    @staticmethod
    def _load_agv_from_stl() -> MeshPart:
        eq_dir = os.path.join(STL_DIR, "equipment")
        agv_p = os.path.join(eq_dir, "agv_amr_robot.stl")
        if os.path.isfile(agv_p):
            return load_stl_as_meshpart(agv_p, use_file_colors=True, scale=1.0)
        return make_box_part((0.0, 0.0, 34.0), (190.0, 145.0, 68.0), (0.95, 0.72, 0.10))

    @staticmethod
    def _load_turntable_from_stl() -> MeshPart:
        eq_dir = os.path.join(STL_DIR, "equipment")
        return load_stl_as_meshpart(os.path.join(eq_dir, "turntable_disc_a1.stl"), use_file_colors=True, scale=1.0)

    @staticmethod
    def _load_gantry_moving_from_stl():
        eq_dir = os.path.join(STL_DIR, "equipment")
        carriage_b = load_stl_as_meshpart(os.path.join(eq_dir, "gantry_carriage_b1.stl"), use_file_colors=True, scale=1.0)
        p_off = os.path.join(eq_dir, "gantry_actuator_c1_off.stl")
        p_on = os.path.join(eq_dir, "gantry_actuator_c1_on.stl")
        if not os.path.isfile(p_off):
            p_off = os.path.join(eq_dir, "gantry_actuator_c1.stl")
            p_on = p_off
        act_off = load_stl_as_meshpart(p_off, use_file_colors=True, scale=1.0)
        act_on = load_stl_as_meshpart(p_on, use_file_colors=True, scale=1.0)
        return carriage_b, (act_off, act_on)

    @staticmethod
    def _load_workpieces_from_stl():
        wp_dir = os.path.join(STL_DIR, "workpieces")
        box_body = load_stl_as_meshpart(os.path.join(wp_dir, "box_body.stl"), rgb=(0.94, 0.76, 0.14), use_file_colors=False, scale=1.0)
        box_open_p = os.path.join(wp_dir, "box_body_open.stl")
        if os.path.isfile(box_open_p):
            box_body_open = load_stl_as_meshpart(box_open_p, use_file_colors=True, scale=1.0)
        else:
            box_body_open = box_body

        box_lid_raw = load_stl_as_meshpart(os.path.join(wp_dir, "box_lid.stl"), rgb=(0.88, 0.90, 0.94), use_file_colors=False, scale=1.0)
        seam_cyan = (0.05, 0.88, 0.98)
        seam_ng = (0.96, 0.18, 0.14)

        # Nắp hộp thiếc viền mí đạt chuẩn OK (4 cạnh kín khít)
        box_lid_weld_ok = MeshPart.concat([
            load_stl_as_meshpart(os.path.join(wp_dir, "box_lid.stl"), rgb=(0.74, 0.93, 0.97), use_file_colors=False, scale=1.0),
            make_box_part((0.0, -28.2, 17.3), (45.0, 2.8, 0.8), seam_cyan),
            make_box_part((0.0,  28.2, 17.3), (45.0, 2.8, 0.8), seam_cyan),
            make_box_part((-21.2, 0.0, 17.3), (2.8, 59.0, 0.8), seam_cyan),
            make_box_part(( 21.2, 0.0, 17.3), (2.8, 59.0, 0.8), seam_cyan),
        ])
        # Nắp hộp thiếc viền mí lỗi NG (mí hở đứt đoạn + biến dạng đỏ cam)
        box_lid_weld_ng = MeshPart.concat([
            load_stl_as_meshpart(os.path.join(wp_dir, "box_lid.stl"), rgb=(0.86, 0.76, 0.76), use_file_colors=False, scale=1.0),
            make_box_part((0.0, -28.2, 17.3), (45.0, 2.8, 0.8), seam_ng),
            make_box_part((-11.0, 28.2, 17.3), (20.0, 2.8, 0.8), seam_ng),
            make_box_part((-21.2, 0.0, 17.3), (2.8, 59.0, 0.8), seam_ng),
            make_box_part(( 21.2, -16.0, 17.3), (3.4, 22.0, 1.0), (0.35, 0.12, 0.10)),
        ])

        # Mô hình Chai công nghiệp (Thân chai PET xanh ngọc + đai nhãn trắng + cổ chai + nắp vặn & vòng niêm phong)
        bottle_label_band = make_cyl_part((0.0, 0.0, -7.5), (0.0, 0.0, -1.5), 19.8, (0.96, 0.98, 1.00), n_sides=18, caps=False)
        bottle_neck_ring = make_cyl_part((0.0, 0.0, 13.0), (0.0, 0.0, 14.3), 12.6, (0.82, 0.90, 0.96), n_sides=16, caps=False)

        cyl_body_shell = load_stl_as_meshpart(os.path.join(wp_dir, "cyl_body.stl"), rgb=(0.14, 0.72, 0.88), use_file_colors=False, scale=1.0)
        cyl_body = MeshPart.concat([cyl_body_shell, bottle_label_band, bottle_neck_ring])

        cyl_open_p = os.path.join(wp_dir, "cyl_body_open.stl")
        if os.path.isfile(cyl_open_p):
            cyl_open_shell = load_stl_as_meshpart(cyl_open_p, rgb=(0.14, 0.72, 0.88), use_file_colors=False, scale=1.0)
            cyl_open_bore = make_cyl_part((0.0, 0.0, 10.0), (0.0, 0.0, 16.6), 8.4, (0.06, 0.24, 0.34), n_sides=14, caps=True)
            cyl_body_open = MeshPart.concat([cyl_open_shell, bottle_label_band, bottle_neck_ring, cyl_open_bore])
        else:
            cyl_body_open = cyl_body

        cyl_lid_raw = load_stl_as_meshpart(os.path.join(wp_dir, "cyl_lid.stl"), rgb=(0.95, 0.45, 0.14), use_file_colors=False, scale=1.0)
        cyl_lid_weld_ok = MeshPart.concat([
            load_stl_as_meshpart(os.path.join(wp_dir, "cyl_lid.stl"), rgb=(0.98, 0.50, 0.16), use_file_colors=False, scale=1.0),
            make_cyl_part((0.0, 0.0, 14.3), (0.0, 0.0, 15.4), 12.9, seam_cyan, n_sides=16, cap_hole_radius=10.6),
        ])
        cyl_lid_weld_ng = MeshPart.concat([
            load_stl_as_meshpart(os.path.join(wp_dir, "cyl_lid.stl"), rgb=(0.75, 0.38, 0.38), use_file_colors=False, scale=1.0),
            make_cyl_part((0.0, 0.0, 14.3), (0.0, 0.0, 15.5), 13.0, seam_ng, n_sides=14, cap_hole_radius=10.4),
            make_box_part((8.5, 6.5, 16.5), (7.5, 6.5, 2.2), (0.32, 0.10, 0.10)),
        ])

        # Nắp chai rời độc lập gắn dưới đầu hút Gantry C1 khi Gantry lấy nắp từ Ổ cấp nắp
        lid_only_box = make_box_part((0.0, 0.0, 0.0), (45.2, 59.2, 4.2), (0.88, 0.91, 0.95))
        lid_only_cyl = make_cyl_part((0.0, 0.0, -3.0), (0.0, 0.0, 3.0), 12.4, (0.96, 0.48, 0.15), n_sides=18)
        lid_only_templates = {
            "box_lid": lid_only_box,
            "cyl_lid": lid_only_cyl,
        }

        vn_puck = MeshPart.concat([
            make_box_part((0.0, 0.0, 0.0), (38.0, 50.0, 14.0), (0.86, 0.16, 0.16)),
            make_box_part((0.0, 0.0, 7.6), (12.0, 12.0, 1.2), (0.98, 0.88, 0.10)),
        ])
        jp_puck = MeshPart.concat([
            make_box_part((0.0, 0.0, 0.0), (38.0, 50.0, 14.0), (0.95, 0.96, 0.98)),
            make_cyl_part((0.0, 0.0, 7.0), (0.0, 0.0, 8.2), 7.5, (0.86, 0.14, 0.16), n_sides=10),
        ])

        box_unwelded = MeshPart.concat([box_body, box_lid_raw])
        box_ok = MeshPart.concat([box_body, box_lid_weld_ok])
        box_ng = MeshPart.concat([box_body, box_lid_weld_ng])

        cyl_unwelded = MeshPart.concat([cyl_body, cyl_lid_raw])
        cyl_ok = MeshPart.concat([cyl_body, cyl_lid_weld_ok])
        cyl_ng = MeshPart.concat([cyl_body, cyl_lid_weld_ng])

        templates = {
            # Khóa 4 chiều: (kind, has_lid, welded, weld_ok)
            ("box_lid", False, False, True):  box_body_open,
            ("box_lid", False, False, False): box_body_open,
            ("box_lid", True,  False, True):  box_unwelded,
            ("box_lid", True,  False, False): box_unwelded,
            ("box_lid", True,  True,  True):  box_ok,
            ("box_lid", True,  True,  False): box_ng,
            ("cyl_lid", False, False, True):  cyl_body_open,
            ("cyl_lid", False, False, False): cyl_body_open,
            ("cyl_lid", True,  False, True):  cyl_unwelded,
            ("cyl_lid", True,  False, False): cyl_unwelded,
            ("cyl_lid", True,  True,  True):  cyl_ok,
            ("cyl_lid", True,  True,  False): cyl_ng,
            ("vn_flag", True,  False, True):  vn_puck,
            ("vn_flag", True,  True,  True):  vn_puck,
            ("jp_flag", True,  False, True):  jp_puck,
            ("jp_flag", True,  True,  True):  jp_puck,
            # Tương thích ngược khóa 2 chiều: (kind, welded)
            ("box_lid", False): box_unwelded,
            ("box_lid", True):  box_ok,
            ("cyl_lid", False): cyl_unwelded,
            ("cyl_lid", True):  cyl_ok,
            ("vn_flag", False): vn_puck,
            ("vn_flag", True):  vn_puck,
            ("jp_flag", False): jp_puck,
            ("jp_flag", True):  jp_puck,
        }
        return templates, lid_only_templates

    @staticmethod
    def _make_sensor_led_meshes():
        on_rgb = (1.0, 0.16, 0.16)
        off_rgb = (0.14, 0.88, 0.38)
        positions = {
            "S_IN_DROP":  (156.0, P.Y_DROP, 23.2),
            "S_CONV":     (156.0, P.Y_CONV_PICK, 23.2),
            "S_WELD":     (156.0, P.Y_WELD, 23.2),
            "S_EXIT":     (156.0, P.Y_EXIT, 23.2),
            "S_PAL":      (25.0, -307.0, 7.2),
            "S_ROT_PART": (P.TT_X, P.TT_Y - P.TT_RADIUS - 12.0, 10.2),
            "S_HOME_A":   (P.TT_X - P.TT_RADIUS - 12.0, P.TT_Y, 10.2),
        }
        out = {}
        for s_key, pos in positions.items():
            out[(s_key, True)] = make_box_part(pos, (5.5, 5.5, 4.5), on_rgb)
            out[(s_key, False)] = make_box_part(pos, (5.5, 5.5, 4.5), off_rgb)
        return out

    @staticmethod
    def _make_andon_lamp_meshes():
        """Đèn tháp tín hiệu công nghiệp Andon 3 tầng (Đỏ - Vàng - Xanh lá) trên đỉnh cột góc nhà xưởng (-295, +745)."""
        ax, ay = -295.0, 745.0
        dim_r, brt_r = (0.38, 0.12, 0.12), (1.0, 0.14, 0.14)
        dim_y, brt_y = (0.40, 0.33, 0.10), (1.0, 0.82, 0.08)
        dim_g, brt_g = (0.10, 0.36, 0.18), (0.12, 0.94, 0.38)

        def build_stack(cr, cy, cg):
            return MeshPart.concat([
                make_cyl_part((ax, ay, 275.0), (ax, ay, 299.0), 15.5, cg, n_sides=12),
                make_cyl_part((ax, ay, 299.0), (ax, ay, 323.0), 15.5, cy, n_sides=12),
                make_cyl_part((ax, ay, 323.0), (ax, ay, 347.0), 15.5, cr, n_sides=12),
            ])

        return {
            "RUN":   build_stack(dim_r, dim_y, brt_g),
            "IDLE":  build_stack(dim_r, brt_y, dim_g),
            "ALARM": build_stack(brt_r, dim_y, dim_g),
        }

    def build_andon_tower(self, state: str = "RUN") -> MeshPart:
        return self.andon_lamp_meshes.get(state, self.andon_lamp_meshes["RUN"])

    def build_peripherals_posed(self, turntable_deg: float, b1_mm: float, c1_mm: float, mag2_on: bool,
                                sq_carton_dx: float = 0.0, cyl_carton_dx: float = 0.0,
                                sq_carton_vis: bool = True, cyl_carton_vis: bool = True,
                                gantry_carrying_lid_kind: str = ""):
        ang = math.radians(turntable_deg)
        T_tt = np.eye(4, dtype=np.float32)
        T_tt[:3, :3] = [[math.cos(ang), -math.sin(ang), 0.0],
                        [math.sin(ang),  math.cos(ang), 0.0],
                        [0.0, 0.0, 1.0]]
        T_tt[:3, 3] = [P.TT_X, P.TT_Y, P.TT_TOP_Z]

        head_x = P.GANTRY_X0 + float(b1_mm)
        z_mag = P.GANTRY_MAG_Z0 + float(c1_mm)

        T_b = np.eye(4, dtype=np.float32)
        T_b[0, 3] = head_x

        T_c = np.eye(4, dtype=np.float32)
        T_c[:3, 3] = [head_x, P.GANTRY_Y, z_mag]

        act_c = self.gantry_actuators_c_local[1 if mag2_on else 0]
        res = [
            self.turntable_local.transformed(T_tt),
            self.gantry_carriage_b_local.transformed(T_b),
            act_c.transformed(T_c),
        ]

        if gantry_carrying_lid_kind in self.lid_only_templates:
            T_lid = np.eye(4, dtype=np.float32)
            T_lid[:3, 3] = [head_x, P.GANTRY_Y, z_mag - 2.2]
            res.append(self.lid_only_templates[gantry_carrying_lid_kind].transformed(T_lid))

        if sq_carton_vis:
            T_sq = np.eye(4, dtype=np.float32)
            T_sq[:3, 3] = [P.BOX_SQ_HOME_XY[0] + float(sq_carton_dx), P.BOX_SQ_HOME_XY[1], 0.0]
            res.append(self.carton_sq_local.transformed(T_sq))

        if cyl_carton_vis:
            T_cyl = np.eye(4, dtype=np.float32)
            T_cyl[:3, 3] = [P.BOX_CYL_HOME_XY[0] + float(cyl_carton_dx), P.BOX_CYL_HOME_XY[1], 0.0]
            res.append(self.carton_cyl_local.transformed(T_cyl))

        for _fn, _fp, custom_mp in self.custom_parts:
            res.append(custom_mp)
        return res

    def build_agv_posed(self, agv_pos, agv_yaw_deg: float, agv_cargo=None):
        """Dựng Xe tự hành AGV trên sàn nhà xưởng kèm thùng hàng + 4 thành phẩm trên lưng con lăn AGV."""
        yaw_r = math.radians(float(agv_yaw_deg))
        ca, sa = math.cos(yaw_r), math.sin(yaw_r)
        T_agv = np.eye(4, dtype=np.float32)
        T_agv[:3, :3] = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]
        T_agv[:3, 3] = [float(agv_pos[0]), float(agv_pos[1]), P.FACTORY_FLOOR_Z]
        parts = [self.agv_local.transformed(T_agv)]

        if agv_cargo is not None:
            ck = agv_cargo.get("kind", "square")
            c_tpl = self.carton_sq_local if ck == "square" else self.carton_cyl_local
            z_carton_origin = P.AGV_DECK_Z + 14.0  # Đáy thùng (-14 mm) nằm khít trên mặt con lăn AGV (-192 mm)
            T_c = np.eye(4, dtype=np.float32)
            T_c[:3, 3] = [float(agv_pos[0]), float(agv_pos[1]), z_carton_origin]
            parts.append(c_tpl.transformed(T_c))

            for it_kind, it_welded, rel_vec in agv_cargo.get("items_rel", []):
                rx, ry, rz = float(rel_vec[0]), float(rel_vec[1]), float(rel_vec[2])
                p_it = [float(agv_pos[0]) + rx, float(agv_pos[1]) + ry, z_carton_origin + rz]
                parts.append(self.build_item_posed(p_it, 0.0, None, it_kind, it_welded, has_lid=True, weld_ok=True))

        return parts

    def build_warehouse_cartons_posed(self, warehouse_cartons):
        """Dựng các thùng thành phẩm đã được AGV xếp ngay ngắn lên Tầng 1 (Hộp Thiếc) & Tầng 2 (Lon Đồ Hộp) của Kệ Kho."""
        parts = []
        cell_offs = [(-27.0, -34.0), (27.0, -34.0), (-27.0, 34.0), (27.0, 34.0)]
        for ck, cp in warehouse_cartons:
            cx, cy, cz = float(cp[0]), float(cp[1]), float(cp[2])
            T_c = np.eye(4, dtype=np.float32)
            T_c[:3, 3] = [cx, cy, cz]
            if ck == "square":
                parts.append(self.carton_sq_local.transformed(T_c))
                for ox, oy in cell_offs:
                    parts.append(self.build_item_posed([cx + ox, cy + oy, cz + 7.0], 0.0, None, "box_lid", True, has_lid=True, weld_ok=True))
            else:
                parts.append(self.carton_cyl_local.transformed(T_c))
                for ox, oy in cell_offs:
                    parts.append(self.build_item_posed([cx + ox, cy + oy, cz + 9.0], 0.0, None, "cyl_lid", True, has_lid=True, weld_ok=True))
        return parts

    def build_sensor_leds(self, sensors: dict):
        return [
            self.sensor_led_meshes[(k, bool(sensors.get(k, False)))]
            for k in ("S_IN_DROP", "S_CONV", "S_WELD", "S_EXIT", "S_PAL", "S_ROT_PART", "S_HOME_A")
        ]

    def build_item_posed(self, pos, yaw_deg, R_override, kind, welded, has_lid: bool = True, weld_ok: bool = True):
        key4 = (kind, bool(has_lid), bool(welded), bool(weld_ok))
        tpl = self.workpiece_templates.get(
            key4,
            self.workpiece_templates.get((kind, bool(welded)), self.workpiece_templates[("box_lid", False)])
        )
        T = np.eye(4, dtype=np.float32)
        if R_override is not None:
            T[:3, :3] = R_override
        else:
            ang = math.radians(yaw_deg)
            T[:3, :3] = [[math.cos(ang), -math.sin(ang), 0.0],
                         [math.sin(ang),  math.cos(ang), 0.0],
                         [0.0, 0.0, 1.0]]
        T[:3, 3] = pos
        return tpl.transformed(T)