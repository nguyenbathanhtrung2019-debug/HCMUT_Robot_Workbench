#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
widgets.py — Bộ dựng hình 3D thời gian thực Vectorized NumPy + Tkinter Canvas C-API (Fast3DViewport)
và các thành phần giao diện dùng chung:
- Đạt ~45 - 55 FPS (Backface Culling + Blinn-Phong RealView Shading mảng hóa + Polygon Pool phân tầng).
- Phân lớp chuẩn xác giữa Sàn nhà máy / Line từ AGV, Xe tự hành AGV, Mặt bàn nhôm và 3 Robot + Kệ Kho.
- Hỗ trợ đầy đủ Orbit 360° (chuột trái), Pan dịch tâm (chuột phải), Zoom thu phóng (con lăn / thanh trượt / nút +/-).
"""

import math
import tkinter as tk
import numpy as np

LIGHT_KEY = np.array([-0.38, -0.48, 0.79], dtype=np.float32)
LIGHT_KEY /= np.linalg.norm(LIGHT_KEY)
LIGHT_FILL = np.array([0.62, 0.35, 0.70], dtype=np.float32)
LIGHT_FILL /= np.linalg.norm(LIGHT_FILL)


def shade_realview_rgb255(C: np.ndarray, N: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
    """Đổ bóng 3-Point Studio + Phản xạ kim loại Blinn-Phong chuẩn SolidWorks RealView (Vectorized NumPy)."""
    ndotl_k = np.maximum(0.0, N @ LIGHT_KEY)
    ndotl_f = np.maximum(0.0, N @ LIGHT_FILL)
    half_v = LIGHT_KEY - view_dir
    hl = float(np.linalg.norm(half_v))
    if hl > 1e-6:
        half_v = half_v / hl
    ndoth = np.maximum(0.0, N @ half_v)
    spec = (ndoth * ndoth)
    spec = spec * spec
    spec = spec * spec  # (N·H)^8 tạo ánh kim sắc nét trên cạnh vát nhôm/thép/sơn bóng
    diff = (0.44 + 0.45 * ndotl_k + 0.14 * ndotl_f)[:, None]
    rgb_f = C * diff + (0.105 * spec)[:, None]
    return np.clip(rgb_f * 255.0, 0.0, 255.0).astype(np.uint8)


class MeshPart:
    """Khối đa giác 3D tiền tính toán gồm các mặt tứ giác (N, 4, 3) kèm pháp tuyến đơn vị hướng ra ngoài."""

    __slots__ = ("verts_local", "normals_local", "base_rgb")

    def __init__(self, verts_local, normals_local, base_rgb):
        self.verts_local = np.asarray(verts_local, dtype=np.float32)
        self.normals_local = np.asarray(normals_local, dtype=np.float32)
        self.base_rgb = np.asarray(base_rgb, dtype=np.float32)

    @staticmethod
    def concat(parts):
        valid = [p for p in parts if p is not None and len(p.verts_local) > 0]
        if not valid:
            return MeshPart(np.zeros((0, 4, 3), np.float32),
                            np.zeros((0, 3), np.float32),
                            np.zeros((0, 3), np.float32))
        return MeshPart(
            np.concatenate([p.verts_local for p in valid], axis=0),
            np.concatenate([p.normals_local for p in valid], axis=0),
            np.concatenate([p.base_rgb for p in valid], axis=0),
        )

    def transformed(self, T_4x4, override_rgb=None):
        if len(self.verts_local) == 0:
            return self
        R = np.asarray(T_4x4[:3, :3], dtype=np.float32)
        p = np.asarray(T_4x4[:3, 3], dtype=np.float32)
        v_new = self.verts_local @ R.T + p
        n_new = self.normals_local @ R.T
        if override_rgb is not None:
            c_arr = np.broadcast_to(np.asarray(override_rgb, dtype=np.float32), self.base_rgb.shape).copy()
        else:
            c_arr = self.base_rgb
        return MeshPart(v_new, n_new, c_arr)


def make_box_part(center, size, rgb, R=None) -> MeshPart:
    cx, cy, cz = center
    lx, ly, lz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    corners = np.array([
        [-lx, -ly, -lz], [ lx, -ly, -lz], [ lx,  ly, -lz], [-lx,  ly, -lz],
        [-lx, -ly,  lz], [ lx, -ly,  lz], [ lx,  ly,  lz], [-lx,  ly,  lz],
    ], dtype=np.float32)
    idx_faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [1, 2, 6, 5],
        [3, 0, 4, 7],
    ]
    raw_normals = np.array([
        [ 0,  0, -1],
        [ 0,  0,  1],
        [ 0, -1,  0],
        [ 0,  1,  0],
        [ 1,  0,  0],
        [-1,  0,  0],
    ], dtype=np.float32)
    if R is not None:
        Rf = np.asarray(R, dtype=np.float32)
        corners = corners @ Rf.T
        raw_normals = raw_normals @ Rf.T
    corners += np.array([cx, cy, cz], dtype=np.float32)
    verts = corners[idx_faces]
    cols = np.broadcast_to(np.asarray(rgb[:3], dtype=np.float32), (6, 3)).copy()
    return MeshPart(verts, raw_normals, cols)


def make_cyl_part(p0, p1, radius, rgb, n_sides=12, caps=True, cap_hole_radius=0.0) -> MeshPart:
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-5:
        return MeshPart(np.zeros((0, 4, 3), np.float32),
                        np.zeros((0, 3), np.float32),
                        np.zeros((0, 3), np.float32))
    z_dir = axis / length
    ref = np.array([0.0, 0.0, 1.0], np.float32) if abs(float(z_dir[2])) < 0.9 else np.array([1.0, 0.0, 0.0], np.float32)
    x_dir = np.cross(ref, z_dir)
    x_dir /= np.linalg.norm(x_dir)
    y_dir = np.cross(z_dir, x_dir)

    angs = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False, dtype=np.float32)
    dirs = np.cos(angs)[:, None] * x_dir[None, :] + np.sin(angs)[:, None] * y_dir[None, :]
    c0 = p0[None, :] + radius * dirs
    c1 = p1[None, :] + radius * dirs

    quads = []
    norms = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        quads.append([c0[i], c0[j], c1[j], c1[i]])
        n_mid = dirs[i] + dirs[j]
        n_mid /= np.linalg.norm(n_mid)
        norms.append(n_mid)

    if caps:
        if cap_hole_radius > 1e-4:
            c0_in = p0[None, :] + cap_hole_radius * dirs
            c1_in = p1[None, :] + cap_hole_radius * dirs
            for i in range(n_sides):
                j = (i + 1) % n_sides
                quads.append([c0_in[j], c0[j], c0[i], c0_in[i]])
                norms.append(-z_dir)
                quads.append([c1_in[i], c1[i], c1[j], c1_in[j]])
                norms.append(z_dir)
        else:
            for i in range(0, n_sides, 2):
                if i + 2 <= n_sides:
                    j = i + 1
                    k = (i + 2) % n_sides
                    quads.append([p0, c0[k], c0[j], c0[i]])
                    norms.append(-z_dir)
                    quads.append([p1, c1[i], c1[j], c1[k]])
                    norms.append(z_dir)
                else:
                    quads.append([p0, c0[0], c0[i], p0])
                    norms.append(-z_dir)
                    quads.append([p1, c1[i], c1[0], p1])
                    norms.append(z_dir)

    verts = np.asarray(quads, dtype=np.float32)
    normals = np.asarray(norms, dtype=np.float32)
    cols = np.broadcast_to(np.asarray(rgb[:3], dtype=np.float32), (len(verts), 3)).copy()
    return MeshPart(verts, normals, cols)


class Fast3DViewport(tk.Frame):
    """Khung nhìn 3D tương tác tốc độ cao (Orbit / Pan / Zoom) không bao giờ cắt mất hình."""

    def __init__(self, parent, on_preset_select=None):
        super().__init__(parent, bg="#0f1f3d")
        self.on_preset_select = on_preset_select

        self.azim_deg = -38.0
        self.elev_deg = 31.0
        self.zoom = 0.80
        self.cam_target = np.array([175.0, 125.0, 28.0], dtype=np.float32)
        self.cam_dist = 1620.0
        self.focal_base = 880.0
        self.factory_floor_mode = True

        self._drag_mode = None
        self._last_xy = (0, 0)

        self._grid_ids = []
        self._floor_poly_pool = []
        self._agv_poly_pool = []
        self._agv_poly_hex = []
        self._agv_poly_vis = []
        self._agv_behind_table = None
        self._bg_poly_pool = []
        self._bg_last_sig = None
        self._poly_pool = []
        self._poly_hex = []
        self._poly_vis = []
        self._beam_ids = []
        self._marker_pool = []
        self._label_ids = []
        self._hud_id = None
        self._warn_id = None
        self._last_hud_text = ""
        self._last_warn_text = ""

        self._build_toolbar()
        self.canvas = tk.Canvas(self, bg="#0f1f3d", highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<ButtonPress-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_mouse_up)

        self.canvas.bind("<ButtonPress-2>", self._on_pan_down)
        self.canvas.bind("<B2-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-2>", self._on_mouse_up)

        self.canvas.bind("<ButtonPress-3>", self._on_pan_down)
        self.canvas.bind("<B3-Motion>", self._on_mouse_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_mouse_up)

        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda _e: self.adjust_zoom(1.12))
        self.canvas.bind("<Button-5>", lambda _e: self.adjust_zoom(1.0 / 1.12))

        self._init_floor_grid()
        self._preallocate_pools(initial_polys=850)

    def _build_toolbar(self):
        bar = tk.Frame(self, bg="#d5dce3", height=30, pady=2)
        bar.pack(fill=tk.X, side=tk.TOP)

        btn_cfg = {"bg": "#ffffff", "fg": "#1e293b", "relief": tk.GROOVE, "font": ("Segoe UI", 8, "bold"), "padx": 6}
        tk.Button(bar, text="🔍 + Phóng to", command=lambda: self.adjust_zoom(1.18), **btn_cfg).pack(side=tk.LEFT, padx=(6, 2))
        tk.Button(bar, text="🔍 − Thu nhỏ", command=lambda: self.adjust_zoom(1.0 / 1.18), **btn_cfg).pack(side=tk.LEFT, padx=2)
        tk.Button(bar, text="⛶ Vừa khung (Fit)", command=self.reset_fit_view, **btn_cfg).pack(side=tk.LEFT, padx=2)

        tk.Label(bar, text="Zoom:", bg="#d5dce3", fg="#334155", font=("Segoe UI", 8)).pack(side=tk.LEFT, padx=(8, 2))
        self.var_zoom_scale = tk.DoubleVar(value=78.0)
        self.scl_zoom = tk.Scale(
            bar, from_=35, to=300, orient=tk.HORIZONTAL, variable=self.var_zoom_scale,
            showvalue=False, length=95, sliderlength=14, bg="#d5dce3", highlightthickness=0,
            command=self._on_zoom_slider
        )
        self.scl_zoom.pack(side=tk.LEFT, padx=2)
        self.lbl_zoom_pct = tk.Label(bar, text="78%", bg="#d5dce3", fg="#0f172a", width=5, font=("Consolas", 8, "bold"))
        self.lbl_zoom_pct.pack(side=tk.LEFT)

        tk.Label(
            bar, text="Chuột trái: Xoay 3D  |  Chuột phải: Kéo dịch (Pan)  |  Con lăn: Thu phóng",
            bg="#d5dce3", fg="#475569", font=("Segoe UI", 7)
        ).pack(side=tk.RIGHT, padx=8)

    def _compute_floor_grid_arrays(self, factory_mode: bool):
        pts_a, pts_b = [], []
        if factory_mode:
            z_floor = -266.5
            xs = range(-900, 1201, 150)
            ys = range(-900, 1201, 150)
            x0, x1, y0, y1 = -900.0, 1200.0, -900.0, 1200.0
        else:
            z_floor = -58.5
            xs = range(-450, 751, 100)
            ys = range(-500, 651, 100)
            x0, x1, y0, y1 = -450.0, 750.0, -500.0, 650.0
        for x in xs:
            pts_a.append([float(x), y0, z_floor])
            pts_b.append([float(x), y1, z_floor])
        for y in ys:
            pts_a.append([x0, float(y), z_floor])
            pts_b.append([x1, float(y), z_floor])
        return np.asarray(pts_a, dtype=np.float32), np.asarray(pts_b, dtype=np.float32)

    def _init_floor_grid(self):
        self._grid_p0, self._grid_p1 = self._compute_floor_grid_arrays(self.factory_floor_mode)
        for _ in range(max(40, len(self._grid_p0))):
            gid = self.canvas.create_line(0, 0, 0, 0, fill="#1e3a66", width=1)
            self._grid_ids.append(gid)

    def set_floor_grid_level(self, factory_mode: bool):
        self.factory_floor_mode = bool(factory_mode)
        self._grid_p0, self._grid_p1 = self._compute_floor_grid_arrays(self.factory_floor_mode)
        self._bg_last_sig = None

    def _preallocate_pools(self, initial_polys=850):
        # Tầng 0: Sàn nhà xưởng + Tường xưởng + Line từ AGV + Vạch OSHA
        for _ in range(260):
            fpid = self.canvas.create_polygon(
                0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, state="hidden", tags=("floor_layer",)
            )
            self._floor_poly_pool.append(fpid)
        # Tầng 1A / 1B: Xe tự hành AGV + Thùng hàng trên AGV (đảo thứ tự trước/sau mặt bàn bằng SAT 0.01ms)
        for _ in range(320):
            apid = self.canvas.create_polygon(
                0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, state="hidden", tags=("agv_layer",)
            )
            self._agv_poly_pool.append(apid)
            self._agv_poly_hex.append("#cccccc")
            self._agv_poly_vis.append(False)
        # Tầng 1B: Khung gầm bàn, Tủ YRC1000micro, Mặt bàn nhôm, Băng tải & Tầng kệ 1
        for _ in range(440):
            bpid = self.canvas.create_polygon(
                0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, state="hidden", tags=("bg_table_layer",)
            )
            self._bg_poly_pool.append(bpid)
        # Tầng 2: 3 Cánh tay Robot, Gantry, Vật phẩm, Thùng hàng & Tầng kệ 2
        for _ in range(initial_polys):
            pid = self.canvas.create_polygon(
                0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, state="hidden", tags=("fg_layer",)
            )
            self._poly_pool.append(pid)
            self._poly_hex.append("#cccccc")
            self._poly_vis.append(False)
        self._hud_id = self.canvas.create_text(
            10, 8, anchor="nw", font=("Consolas", 8, "bold"), fill="#e0f2fe", tags=("overlay",)
        )
        self._warn_id = self.canvas.create_text(
            10, 26, anchor="nw", font=("Segoe UI", 9, "bold"), fill="#f87171", tags=("overlay",)
        )

    def _camera_axes(self):
        az = math.radians(self.azim_deg)
        el = math.radians(self.elev_deg)
        fwd_to_eye = np.array([
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ], dtype=np.float32)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(fwd_to_eye[2])) > 0.985:
            world_up = np.array([-math.cos(az), -math.sin(az), 0.0], dtype=np.float32)
            world_up /= np.linalg.norm(world_up)
        right = np.cross(world_up, fwd_to_eye)
        right /= np.linalg.norm(right)
        up = np.cross(fwd_to_eye, right)
        up /= np.linalg.norm(up)
        view_dir = -fwd_to_eye
        return right, up, view_dir, fwd_to_eye

    def _on_left_down(self, e):
        self._drag_mode = "orbit"
        self._last_xy = (e.x, e.y)

    def _on_pan_down(self, e):
        self._drag_mode = "pan"
        self._last_xy = (e.x, e.y)

    def _on_mouse_up(self, _e):
        self._drag_mode = None

    def _on_mouse_drag(self, e):
        dx = e.x - self._last_xy[0]
        dy = e.y - self._last_xy[1]
        self._last_xy = (e.x, e.y)
        if self._drag_mode == "orbit":
            self.azim_deg = (self.azim_deg - dx * 0.45) % 360.0
            self.elev_deg = max(-15.0, min(88.0, self.elev_deg + dy * 0.38))
        elif self._drag_mode == "pan":
            right, up, _, _ = self._camera_axes()
            pan_scale = 1.15 / max(0.35, self.zoom)
            self.cam_target = self.cam_target - right * (dx * pan_scale) + up * (dy * pan_scale)

    def _on_mouse_wheel(self, e):
        factor = 1.13 if e.delta > 0 else (1.0 / 1.13)
        self.adjust_zoom(factor)

    def _on_zoom_slider(self, val):
        self.zoom = max(0.35, min(3.2, float(val) / 100.0))
        self.lbl_zoom_pct.config(text=f"{int(round(self.zoom * 100))}%")

    def adjust_zoom(self, factor):
        self.zoom = max(0.35, min(3.2, self.zoom * float(factor)))
        self.var_zoom_scale.set(round(self.zoom * 100.0, 1))
        self.lbl_zoom_pct.config(text=f"{int(round(self.zoom * 100))}%")

    def set_view_preset(self, elev, azim, target_xyz=(175.0, 125.0, 28.0), zoom=0.78):
        self.elev_deg = float(elev)
        self.azim_deg = float(azim)
        self.cam_target = np.asarray(target_xyz, dtype=np.float32)
        self.zoom = float(zoom)
        self.var_zoom_scale.set(round(self.zoom * 100.0, 1))
        self.lbl_zoom_pct.config(text=f"{int(round(self.zoom * 100))}%")

    def reset_fit_view(self):
        self.set_view_preset(27.0, -48.0, (175.0, 125.0, 28.0), 0.78)

    def _project_points(self, pts_3d, w, h, right, up, view_dir, eye_pos):
        rel = pts_3d - eye_pos
        x_cam = rel @ right
        y_cam = rel @ up
        z_cam = np.maximum(rel @ view_dir, 80.0)
        scale = (self.focal_base * self.zoom * min(w, h) / 720.0) / z_cam
        sx = (w * 0.5) + x_cam * scale
        sy = (h * 0.5) - y_cam * scale
        return sx, sy, z_cam

    def _update_dynamic_pool(self, parts_list, pool, pool_hex, pool_vis, tag_name, anchor_below_id,
                             w, h, right, up, view_dir, eye_pos, cname):
        combined = MeshPart.concat(parts_list)
        n_total = len(combined.verts_local)
        n_vis = 0
        tcl_cmds = []
        created_new = False
        if n_total > 0:
            V_all = combined.verts_local
            N_all = combined.normals_local
            C_all = combined.base_rgb
            centers = V_all.mean(axis=1)
            vis_mask = np.einsum("ij,ij->i", N_all, eye_pos - centers) > -1e-2
            V = V_all[vis_mask]
            N = N_all[vis_mask]
            C = C_all[vis_mask]
            n_vis = len(V)
            if n_vis > 0:
                sx, sy, zc = self._project_points(V, w, h, right, up, view_dir, eye_pos)
                a1 = np.abs((sx[:, 1] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]) - (sx[:, 2] - sx[:, 0]) * (sy[:, 1] - sy[:, 0]))
                a2 = np.abs((sx[:, 2] - sx[:, 0]) * (sy[:, 3] - sy[:, 0]) - (sx[:, 3] - sx[:, 0]) * (sy[:, 2] - sy[:, 0]))
                pix_mask = (a1 + a2) > 7.5
                sx = sx[pix_mask]
                sy = sy[pix_mask]
                zc = zc[pix_mask]
                N = N[pix_mask]
                C = C[pix_mask]
                n_vis = len(sx)

            if n_vis > 0:
                order = np.argsort(-zc.mean(axis=1))
                rgb_255 = shade_realview_rgb255(C, N, view_dir)
                sx_ord = sx[order]
                sy_ord = sy[order]
                rgb_ord = rgb_255[order]

                while len(pool) < n_vis:
                    pid = self.canvas.create_polygon(
                        0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, state="hidden", tags=(tag_name,)
                    )
                    if anchor_below_id is not None:
                        self.canvas.tag_lower(pid, anchor_below_id)
                    pool.append(pid)
                    pool_hex.append("#cccccc")
                    pool_vis.append(False)
                    created_new = True

                coords_arr = np.empty((n_vis, 8), dtype=np.int32)
                coords_arr[:, 0::2] = np.rint(sx_ord).astype(np.int32)
                coords_arr[:, 1::2] = np.rint(sy_ord).astype(np.int32)
                coords_list = coords_arr.tolist()
                rgb_list = rgb_ord.tolist()

                append_cmd = tcl_cmds.append
                for idx_p in range(n_vis):
                    pid = pool[idx_p]
                    r_c, g_c, b_c = rgb_list[idx_p]
                    hex_c = f"#{r_c:02x}{g_c:02x}{b_c:02x}"
                    c0, c1, c2, c3, c4, c5, c6, c7 = coords_list[idx_p]
                    if c4 == c6 and c5 == c7:
                        append_cmd(f"{cname} coords {pid} {c0} {c1} {c2} {c3} {c4} {c5}")
                    else:
                        append_cmd(f"{cname} coords {pid} {c0} {c1} {c2} {c3} {c4} {c5} {c6} {c7}")
                    if not pool_vis[idx_p]:
                        append_cmd(f"{cname} itemconfigure {pid} -fill {hex_c} -state normal")
                        pool_hex[idx_p] = hex_c
                        pool_vis[idx_p] = True
                    elif pool_hex[idx_p] != hex_c:
                        append_cmd(f"{cname} itemconfigure {pid} -fill {hex_c}")
                        pool_hex[idx_p] = hex_c

        for idx_p in range(n_vis, len(pool)):
            if pool_vis[idx_p]:
                tcl_cmds.append(f"{cname} itemconfigure {pool[idx_p]} -state hidden")
                pool_vis[idx_p] = False
        return tcl_cmds, created_new

    def render(self, mesh_parts, polylines=None, points_markers=None, labels_3d=None,
               hud_text="", warn_text="", bg_static_mesh=None, agv_parts=None, agv_center_xy=None):
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 40 or h < 40:
            w, h = 740, 620

        right, up, view_dir, fwd_to_eye = self._camera_axes()
        eye_pos = self.cam_target + fwd_to_eye * self.cam_dist
        tk_call = self.canvas.tk.call
        cname = self.canvas._w
        c_cfg = self.canvas.itemconfigure
        need_raise_overlay = False

        cam_sig = (
            round(self.elev_deg, 2), round(self.azim_deg, 2), round(self.zoom, 4),
            round(float(self.cam_target[0]), 1), round(float(self.cam_target[1]), 1), round(float(self.cam_target[2]), 1),
            w, h, id(bg_static_mesh)
        )
        use_split_bg = (bg_static_mesh is not None) and (self.elev_deg > 4.0)

        # 1. Lưới sàn 3D, Tầng Sàn nhà máy (Z <= -245) & Tầng Bàn tĩnh (CHỈ tính khi xoay/zoom Camera -> 0.0 ms khi chạy tự động!)
        if cam_sig != self._bg_last_sig:
            self._bg_last_sig = cam_sig
            gx0, gy0, _ = self._project_points(self._grid_p0, w, h, right, up, view_dir, eye_pos)
            gx1, gy1, _ = self._project_points(self._grid_p1, w, h, right, up, view_dir, eye_pos)
            gx0_l, gy0_l = gx0.tolist(), gy0.tolist()
            gx1_l, gy1_l = gx1.tolist(), gy1.tolist()
            n_g_use = len(gx0_l)
            for i, gid in enumerate(self._grid_ids):
                if i < n_g_use:
                    tk_call(cname, "coords", gid, gx0_l[i], gy0_l[i], gx1_l[i], gy1_l[i])
                    tk_call(cname, "itemconfigure", gid, "-state", "normal")
                else:
                    tk_call(cname, "itemconfigure", gid, "-state", "hidden")

            n_fl_vis = 0
            n_bg_vis = 0
            if use_split_bg and len(bg_static_mesh.verts_local) > 0:
                Vb_all = bg_static_mesh.verts_local
                Nb_all = bg_static_mesh.normals_local
                Cb_all = bg_static_mesh.base_rgb
                b_mask = np.einsum("ij,ij->i", Nb_all, eye_pos - Vb_all.mean(axis=1)) > -1e-2
                Vb, Nb, Cb = Vb_all[b_mask], Nb_all[b_mask], Cb_all[b_mask]
                if len(Vb) > 0:
                    bsx, bsy, bzc = self._project_points(Vb, w, h, right, up, view_dir, eye_pos)
                    b_rgb = shade_realview_rgb255(Cb, Nb, view_dir)
                    z_max_b = Vb[:, :, 2].max(axis=1)

                    # Tầng Sàn (Z <= -245: Epoxy + Vạch OSHA + Line từ AGV + Trạm sạc)
                    fl_m = z_max_b <= -245.0
                    if np.any(fl_m):
                        fsx, fsy, fzc, frgb, fzm = bsx[fl_m], bsy[fl_m], bzc[fl_m], b_rgb[fl_m], z_max_b[fl_m]
                        tier_f = np.where(fzm <= -259.8, 0, 1)
                        f_ord = np.lexsort((-fzc.mean(axis=1), tier_f))
                        fsx, fsy, frgb = fsx[f_ord], fsy[f_ord], frgb[f_ord]
                        n_fl_vis = len(fsx)
                        while len(self._floor_poly_pool) < n_fl_vis:
                            fpid = self.canvas.create_polygon(
                                0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, tags=("floor_layer",)
                            )
                            self.canvas.tag_lower(fpid, self._agv_poly_pool[0])
                            self.canvas.tag_lower(fpid, self._bg_poly_pool[0])
                            self._floor_poly_pool.append(fpid)
                        f_coords = np.empty((n_fl_vis, 8), dtype=np.int32)
                        f_coords[:, 0::2] = np.rint(fsx).astype(np.int32)
                        f_coords[:, 1::2] = np.rint(fsy).astype(np.int32)
                        f_cl = f_coords.tolist()
                        f_rl = frgb.tolist()
                        for idx_f in range(n_fl_vis):
                            fpid = self._floor_poly_pool[idx_f]
                            rc, gc, bc = f_rl[idx_f]
                            tk_call(cname, "coords", fpid, *f_cl[idx_f])
                            tk_call(cname, "itemconfigure", fpid, "-fill", f"#{rc:02x}{gc:02x}{bc:02x}", "-state", "normal")

                    # Tầng Bàn & Gầm bàn (Z > -245: Gầm bàn + Tủ YRC + Mặt bàn + Băng tải + Thùng NG)
                    tb_m = ~fl_m
                    if np.any(tb_m):
                        tsx, tsy, tzc, trgb, tzm = bsx[tb_m], bsy[tb_m], bzc[tb_m], b_rgb[tb_m], z_max_b[tb_m]
                        tier_t = np.where(tzm <= -57.0, 2, np.where(tzm <= -20.2, 3, 4))
                        t_ord = np.lexsort((-tzc.mean(axis=1), tier_t))
                        tsx, tsy, trgb = tsx[t_ord], tsy[t_ord], trgb[t_ord]
                        n_bg_vis = len(tsx)
                        while len(self._bg_poly_pool) < n_bg_vis:
                            bpid = self.canvas.create_polygon(
                                0, 0, 0, 0, 0, 0, 0, 0, fill="#cccccc", outline="", width=0, tags=("bg_table_layer",)
                            )
                            self.canvas.tag_lower(bpid, self._poly_pool[0])
                            self._bg_poly_pool.append(bpid)
                            self._agv_behind_table = None
                        b_coords = np.empty((n_bg_vis, 8), dtype=np.int32)
                        b_coords[:, 0::2] = np.rint(tsx).astype(np.int32)
                        b_coords[:, 1::2] = np.rint(tsy).astype(np.int32)
                        b_cl = b_coords.tolist()
                        b_rl = trgb.tolist()
                        for idx_b in range(n_bg_vis):
                            bpid = self._bg_poly_pool[idx_b]
                            rc, gc, bc = b_rl[idx_b]
                            tk_call(cname, "coords", bpid, *b_cl[idx_b])
                            tk_call(cname, "itemconfigure", bpid, "-fill", f"#{rc:02x}{gc:02x}{bc:02x}", "-state", "normal")

            for idx_f in range(n_fl_vis, len(self._floor_poly_pool)):
                tk_call(cname, "itemconfigure", self._floor_poly_pool[idx_f], "-state", "hidden")
            for idx_b in range(n_bg_vis, len(self._bg_poly_pool)):
                tk_call(cname, "itemconfigure", self._bg_poly_pool[idx_b], "-state", "hidden")

        if not use_split_bg:
            extra_bg = []
            if bg_static_mesh is not None:
                extra_bg.append(bg_static_mesh)
            if agv_parts:
                extra_bg.extend(agv_parts)
            if extra_bg:
                mesh_parts = extra_bg + list(mesh_parts)
            agv_parts_to_draw = []
        else:
            agv_parts_to_draw = list(agv_parts) if agv_parts else []
            if agv_parts_to_draw and agv_center_xy is not None:
                ax_c, ay_c = float(agv_center_xy[0]), float(agv_center_xy[1])
                ex_c, ey_c = float(eye_pos[0]), float(eye_pos[1])
                behind_tbl = (
                    (ax_c < -185.0 and ex_c > -185.0)
                    or (ax_c > 560.0 and ex_c < 560.0)
                    or (ay_c < -360.0 and ey_c > -360.0)
                    or (ay_c > 660.0 and ey_c < 660.0)
                )
                if behind_tbl != self._agv_behind_table:
                    self._agv_behind_table = behind_tbl
                    if behind_tbl:
                        self.canvas.tag_lower("agv_layer", self._bg_poly_pool[0])
                        self.canvas.tag_raise("agv_layer", self._floor_poly_pool[-1])
                    else:
                        self.canvas.tag_raise("agv_layer", self._bg_poly_pool[-1])
                        self.canvas.tag_lower("agv_layer", self._poly_pool[0])

        # 2A. Lớp động Xe tự hành AGV trên sàn nhà xưởng
        agv_anchor = self._bg_poly_pool[0] if self._agv_behind_table else self._poly_pool[0]
        agv_cmds, _ = self._update_dynamic_pool(
            agv_parts_to_draw, self._agv_poly_pool, self._agv_poly_hex, self._agv_poly_vis,
            "agv_layer", agv_anchor, w, h, right, up, view_dir, eye_pos, cname
        )

        # 2B. Đa giác 3D động chính (3 Robot, Gantry, Vật phẩm, Thùng hàng & Kệ Kho tầng 2)
        fg_cmds, created_fg = self._update_dynamic_pool(
            mesh_parts, self._poly_pool, self._poly_hex, self._poly_vis,
            "fg_layer", None, w, h, right, up, view_dir, eye_pos, cname
        )
        if created_fg:
            need_raise_overlay = True

        all_poly_cmds = agv_cmds + fg_cmds
        if all_poly_cmds:
            self.canvas.tk.eval("\n".join(all_poly_cmds))

        # 3. Đường quỹ đạo 3D, tia laser cảm biến & mối hàn
        used_lines = 0
        if polylines:
            for pts_3d, col_hex, lw, dash in polylines:
                if pts_3d is None or len(pts_3d) < 2:
                    continue
                arr = np.asarray(pts_3d, dtype=np.float32)
                lx, ly, _ = self._project_points(arr, w, h, right, up, view_dir, eye_pos)
                flat = np.empty(len(arr) * 2, dtype=np.float32)
                flat[0::2] = lx
                flat[1::2] = ly
                if used_lines >= len(self._beam_ids):
                    lid = self.canvas.create_line(0, 0, 0, 0, smooth=False, tags=("overlay",))
                    self._beam_ids.append(lid)
                lid = self._beam_ids[used_lines]
                used_lines += 1
                tk_call(cname, "coords", lid, *flat.tolist())
                c_cfg(lid, fill=col_hex, width=lw, dash=dash if dash else (), state="normal")
        for i_l in range(used_lines, len(self._beam_ids)):
            tk_call(cname, "itemconfigure", self._beam_ids[i_l], "-state", "hidden")

        # 4. Điểm đánh dấu (Hồ quang hàn, Điểm đích, Vòng cảnh báo chạm giới hạn 3D)
        used_mk = 0
        if points_markers:
            mk_pts = np.asarray([m[0] for m in points_markers], dtype=np.float32)
            mx, my, _ = self._project_points(mk_pts, w, h, right, up, view_dir, eye_pos)
            mx_l, my_l = mx.tolist(), my.tolist()
            for i_m, (_, rad_px, fill_h, out_h) in enumerate(points_markers):
                if used_mk >= len(self._marker_pool):
                    mid = self.canvas.create_oval(0, 0, 0, 0, width=2.0, tags=("overlay",))
                    self._marker_pool.append(mid)
                mid = self._marker_pool[used_mk]
                used_mk += 1
                cx_s, cy_s = mx_l[i_m], my_l[i_m]
                tk_call(cname, "coords", mid, cx_s - rad_px, cy_s - rad_px, cx_s + rad_px, cy_s + rad_px)
                tk_call(cname, "itemconfigure", mid, "-fill", fill_h, "-outline", out_h, "-state", "normal")
        for i_m in range(used_mk, len(self._marker_pool)):
            tk_call(cname, "itemconfigure", self._marker_pool[i_m], "-state", "hidden")

        # 5. Nhãn chữ 3D
        used_lb = 0
        if labels_3d:
            lb_pts = np.asarray([lb[0] for lb in labels_3d], dtype=np.float32)
            lx, ly, _ = self._project_points(lb_pts, w, h, right, up, view_dir, eye_pos)
            lx_l, ly_l = lx.tolist(), ly.tolist()
            for i_l, (_, txt_s, col_h) in enumerate(labels_3d):
                if used_lb >= len(self._label_ids):
                    tid = self.canvas.create_text(0, 0, font=("Segoe UI", 8, "bold"), tags=("overlay",))
                    self._label_ids.append(tid)
                tid = self._label_ids[used_lb]
                used_lb += 1
                tk_call(cname, "coords", tid, lx_l[i_l], ly_l[i_l])
                tk_call(cname, "itemconfigure", tid, "-text", txt_s, "-fill", col_h, "-state", "normal")
        for i_l in range(used_lb, len(self._label_ids)):
            tk_call(cname, "itemconfigure", self._label_ids[i_l], "-state", "hidden")

        # 6. HUD & Dòng cảnh báo giới hạn chạm điểm
        if hud_text != self._last_hud_text:
            tk_call(cname, "itemconfigure", self._hud_id, "-text", hud_text)
            self._last_hud_text = hud_text
        if warn_text != self._last_warn_text:
            tk_call(cname, "itemconfigure", self._warn_id, "-text", warn_text)
            self._last_warn_text = warn_text

        if need_raise_overlay:
            self.canvas.tag_raise("overlay")