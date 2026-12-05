#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gui.py — Giao diện chính Nhà máy Thông minh Yaskawa MotoMINI (3 Robot + Gantry Lắp nắp + AI OK/NG + Xe tự hành AGV).
Cấu trúc 3 cột chuẩn phòng thí nghiệm & dây chuyền sản xuất công nghiệp:
1. Cột trái  : Bộ lập trình cầm tay YRC1000micro Teach Pendant (chuyển đổi R1 / R2 / R3, JOB, POS/VAR, I/O, ROBOT/FK, PC/UDP).
2. Cột giữa  : Khung nhìn 3D tương tác tốc độ cao Fast3DViewport (Orbit / Pan / Zoom, phân lớp Sàn - AGV - Bàn - Robot - Kệ Kho).
3. Cột phải  : Bảng điều khiển trạm, Tùy chỉnh kiểm lỗi OK/NG, Điều phối Xe tự hành AGV, CONTROL PANEL, I/O BOX & Cảm biến.
"""

import os
import sys
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from app.kin import MotoMini6DOF
    from app.widgets import Fast3DViewport
    from app.scene import StationMeshLibrary
    from app.station import StationController
    from app import plant as P
else:
    from .kin import MotoMini6DOF
    from .widgets import Fast3DViewport
    from .scene import StationMeshLibrary
    from .station import StationController
    from . import plant as P

KEY_PLUS = "qwerty"
KEY_MINUS = "asdfgh"
KEY_JOG_MAP = {
    **{k: (i, +1) for i, k in enumerate(KEY_PLUS)},
    **{k: (i, -1) for i, k in enumerate(KEY_MINUS)},
}


class YaskawaSimulatorApp:
    """Giao diện mô phỏng Nhà máy Thông minh Yaskawa MotoMINI tốc độ cao có bảo vệ giới hạn chạm điểm 3D."""

    VIEW_PRESETS = {
        "Tổng thể": (31.0, -38.0, (165.0, 115.0, 32.0), 0.84),
        "Toàn cảnh Nhà máy & Tuyến AGV": (26.0, -45.0, (140.0, 85.0, -35.0), 0.56),
        "Cận cảnh Xe AGV & Kệ Kho": (27.0, -36.0, (-125.0, -65.0, -110.0), 0.78),
        "Cận cảnh Gantry Lắp nắp & Mâm xoay": (28.0, -44.0, (55.0, 130.0, 58.0), 1.34),
        "Cận cảnh R3 Phân loại OK/NG & Thùng": (35.0, -125.0, (205.0, 465.0, 40.0), 1.14),
        "Cận cảnh Trạm Viền Mí R2": (27.0, -52.0, (245.0, P.Y_WELD, 48.0), 1.52),
        "Cận cảnh Khay cấp R1": (26.0, -52.0, (65.0, -165.0, 35.0), 1.42),
        "Trực diện": (22.0, 0.0, (185.0, 145.0, 55.0), 0.82),
        "Cạnh bên": (20.0, -90.0, (185.0, 145.0, 55.0), 0.80),
        "Trên cao": (82.0, -90.0, (175.0, 125.0, 10.0), 0.72),
    }

    def __init__(self, root: tk.Tk, start_threads: bool = True):
        self.root = root
        self.root.title(
            "MotoMINI 6-DOF Lab Workbench — Trạm Thực Hành & Mô Phỏng Robot Công Nghiệp"
        )
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1620, sw - 20), min(920, sh - 56)
        self.root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+6")
        self.root.minsize(1280, 720)

        self.meshes = StationMeshLibrary()
        self.ctrl = StationController(enable_hse=start_threads)

        self.active_pendant_robot = 0
        self.pendant_screen = "JOB"
        self.high_speed_held = False
        self._keys_down = {}
        self._key_release_timers = {}
        self._ui_tick_job = None

        self._last_job_sig = None
        self._last_cur_line = -1
        self._last_hdr_sig = None
        self._last_sim_run_btn = None
        self._last_sim_txt = None
        self._last_vis_txt = None
        self._last_agv_txt = None
        self._last_buf_txt = None
        self._fps_ema = 45.0
        self._last_frame_t = time.perf_counter()

        self.var_show_trail = tk.BooleanVar(value=True)
        self.var_show_planned = tk.BooleanVar(value=True)
        self.var_show_beams = tk.BooleanVar(value=True)
        self.var_show_labels = tk.BooleanVar(value=True)
        self.var_show_factory = tk.BooleanVar(value=True)
        self.var_auto_refill = tk.BooleanVar(value=True)
        self.var_enable_lock = tk.BooleanVar(value=True)
        self.var_speed = tk.StringVar(value="1x")
        self.var_view = tk.StringVar(value="Tổng thể")
        self.var_logic = tk.StringVar(value=StationController.LOGIC_MODES[0])
        self.var_ng_rate = tk.StringVar(value=StationController.NG_RATE_MODES[0])

        self._build_menubar()
        self._build_main_layout()
        self._bind_keyboard_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        if start_threads:
            self.ctrl.start_background_loop()
            self._ui_loop()

    # ==========================================================================
    # 1. THANH MENU & BỐ CỤC 3 CỘT CHUẨN PHÒNG THÍ NGHIỆM
    # ==========================================================================
    def _build_menubar(self):
        menubar = tk.Menu(self.root)

        m_scene = tk.Menu(menubar, tearoff=0)
        for idx, name in enumerate(StationController.LOGIC_MODES):
            m_scene.add_command(label=name, command=lambda i=idx: self._select_logic_mode_by_idx(i))
        m_scene.add_separator()
        m_scene.add_command(label="Thư viện & Nạp mô hình CAD .STL (SolidWorks)...", command=self._open_stl_manager_dialog)
        m_scene.add_command(label="Đặt lại cảnh (Reset)", command=self._on_reset_scene)
        m_scene.add_command(label="Thoát", command=self._on_close)
        menubar.add_cascade(label="Cảnh", menu=m_scene)

        m_view = tk.Menu(menubar, tearoff=0)
        for vname in self.VIEW_PRESETS:
            m_view.add_command(label=vname, command=lambda vn=vname: self._set_camera_preset(vn))
        m_view.add_separator()
        m_view.add_command(label="Phóng to (+)", command=lambda: self.viewport.adjust_zoom(1.18))
        m_view.add_command(label="Thu nhỏ (-)", command=lambda: self.viewport.adjust_zoom(1.0 / 1.18))
        m_view.add_command(label="Căn vừa khung (Fit)", command=lambda: self._set_camera_preset("Tổng thể"))
        menubar.add_cascade(label="Xem", menu=m_view)

        m_tp = tk.Menu(menubar, tearoff=0)
        m_tp.add_command(label="Chuyển sang R1 (Gắp cấp phôi)", command=lambda: self._switch_pendant_robot(0))
        m_tp.add_command(label="Chuyển sang R2 (Viền mí nắp thiếc)", command=lambda: self._switch_pendant_robot(1))
        m_tp.add_command(label="Chuyển sang R3 (Kiểm lỗi OK/NG & Đóng thùng)", command=lambda: self._switch_pendant_robot(2))
        menubar.add_cascade(label="Điện thoại (Teach Pendant)", menu=m_tp)

        m_help = tk.Menu(menubar, tearoff=0)
        m_help.add_command(label="Hướng dẫn vận hành & Phím tắt", command=self._show_help_dialog)
        menubar.add_cascade(label="Trợ giúp", menu=m_help)

        self.root.config(menu=menubar)

    def _build_main_layout(self):
        main_pane = tk.Frame(self.root, bg="#d8dde4")
        main_pane.pack(fill=tk.BOTH, expand=True)

        # Cột Trái: Teach Pendant YRC1000micro | Cột Giữa: Khung nhìn 3D | Cột Phải: Bảng điều khiển Nhà máy
        self.left_frame = tk.Frame(main_pane, width=392, bg="#232c3b", relief=tk.RAISED, bd=1)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y)
        self.left_frame.pack_propagate(False)

        self.right_outer = tk.Frame(main_pane, width=468, bg="#e9edf1", relief=tk.GROOVE, bd=1)
        self.right_outer.pack(side=tk.RIGHT, fill=tk.Y)
        self.right_outer.pack_propagate(False)

        self.center_frame = tk.Frame(main_pane, bg="#0f1f3d")
        self.center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._build_teach_pendant(self.left_frame)
        self.viewport = Fast3DViewport(self.center_frame)
        self.viewport.set_floor_grid_level(True)
        self.viewport.pack(fill=tk.BOTH, expand=True)
        self._build_right_control_panel(self.right_outer)

    # ==========================================================================
    # 2. BỘ LẬP TRÌNH CẦM TAY YRC1000micro TEACH PENDANT
    # ==========================================================================
    def _build_teach_pendant(self, parent):
        dock_hdr = tk.Frame(parent, bg="#e5e7eb", height=26)
        dock_hdr.pack(fill=tk.X)
        self.lbl_dock_tp = tk.Label(dock_hdr, text="Teach pendant R1", bg="#e5e7eb", fg="#111827",
                                    font=("Segoe UI", 9, "bold"))
        self.lbl_dock_tp.pack(side=tk.LEFT, padx=5)

        self.btn_sel_r3 = tk.Button(dock_hdr, text="R3 (OK/NG)", width=10, bg="#cbd5e1", fg="#111827",
                                    font=("Segoe UI", 7, "bold"), relief=tk.FLAT,
                                    command=lambda: self._switch_pendant_robot(2))
        self.btn_sel_r3.pack(side=tk.RIGHT, padx=2, pady=2)
        self.btn_sel_r2 = tk.Button(dock_hdr, text="R2 (Viền mí)", width=7, bg="#cbd5e1", fg="#111827",
                                    font=("Segoe UI", 7, "bold"), relief=tk.FLAT,
                                    command=lambda: self._switch_pendant_robot(1))
        self.btn_sel_r2.pack(side=tk.RIGHT, padx=2, pady=2)
        self.btn_sel_r1 = tk.Button(dock_hdr, text="R1 (Gắp)", width=7, bg="#ea580c", fg="white",
                                    font=("Segoe UI", 7, "bold"), relief=tk.FLAT,
                                    command=lambda: self._switch_pendant_robot(0))
        self.btn_sel_r1.pack(side=tk.RIGHT, padx=2, pady=2)

        body = tk.Frame(parent, bg="#232c3b", padx=7, pady=5)
        body.pack(fill=tk.BOTH, expand=True)

        top_bar = tk.Frame(body, bg="#232c3b")
        top_bar.pack(fill=tk.X, pady=(0, 4))
        self.lbl_yrc_title = tk.Label(top_bar, text="YRC1000micro — R1", bg="#232c3b", fg="#f8fafc",
                                      font=("Segoe UI", 10, "bold"))
        self.lbl_yrc_title.pack(side=tk.LEFT)

        self.btn_estop = tk.Button(
            top_bar, text="E-STOP", bg="#dc2626", fg="white", activebackground="#991b1b",
            font=("Segoe UI", 8, "bold"), width=7, bd=3, relief=tk.RAISED,
            highlightbackground="#facc15", highlightthickness=2, command=self._toggle_estop
        )
        self.btn_estop.pack(side=tk.RIGHT, padx=2)

        mode_row = tk.Frame(body, bg="#232c3b")
        mode_row.pack(fill=tk.X, pady=(0, 5))
        self.btn_mode_remote = tk.Button(mode_row, text="REMOTE", width=7, font=("Segoe UI", 8, "bold"),
                                         command=lambda: self._set_pendant_mode("REMOTE"))
        self.btn_mode_play = tk.Button(mode_row, text="PLAY", width=7, font=("Segoe UI", 8, "bold"),
                                       command=lambda: self._set_pendant_mode("PLAY"))
        self.btn_mode_teach = tk.Button(mode_row, text="TEACH", width=7, font=("Segoe UI", 8, "bold"),
                                        command=lambda: self._set_pendant_mode("TEACH"))
        self.btn_tp_start = tk.Button(mode_row, text="START", width=6, bg="#15803d", fg="white",
                                      font=("Segoe UI", 8, "bold"), command=self._on_tp_start)
        self.btn_tp_hold = tk.Button(mode_row, text="HOLD", width=5, bg="#d1d5db", fg="#111827",
                                     font=("Segoe UI", 8, "bold"), command=self._on_tp_hold)
        for b in (self.btn_mode_remote, self.btn_mode_play, self.btn_mode_teach):
            b.pack(side=tk.LEFT, padx=1)
        self.btn_tp_start.pack(side=tk.LEFT, padx=(6, 2))
        self.btn_tp_hold.pack(side=tk.LEFT, padx=1)

        lcd_outer = tk.Frame(body, bg="#244756", bd=2, relief=tk.SUNKEN)
        lcd_outer.pack(fill=tk.X, pady=(0, 5))

        st_bar = tk.Frame(lcd_outer, bg="#285866", pady=2)
        st_bar.pack(fill=tk.X)
        self.lbl_tp_coord = tk.Label(st_bar, text="G-JOINT", bg="#1e4652", fg="white", font=("Consolas", 8, "bold"), padx=4)
        self.lbl_tp_speed = tk.Label(st_bar, text="►► MED", bg="#1e4652", fg="#eab308", font=("Consolas", 8, "bold"), padx=4)
        self.lbl_tp_tool = tk.Label(st_bar, text="TOOL 01", bg="#1e4652", fg="white", font=("Consolas", 8, "bold"), padx=4)
        self.lbl_tp_run = tk.Label(st_bar, text="RUN", bg="#15803d", fg="white", font=("Consolas", 8, "bold"), padx=4)
        self.lbl_tp_servo = tk.Label(st_bar, text="SERVO ON", bg="#0284c7", fg="white", font=("Consolas", 8, "bold"), padx=4)
        for w in (self.lbl_tp_coord, self.lbl_tp_speed, self.lbl_tp_tool, self.lbl_tp_run, self.lbl_tp_servo):
            w.pack(side=tk.LEFT, padx=2)

        menu_strip = tk.Frame(lcd_outer, bg="#dbe9ec")
        menu_strip.pack(fill=tk.X)
        for m_txt, scr in [("JOB", "JOB"), ("POS/VAR", "VAR"), ("IN/OUT", "IO"), ("ROBOT/FK", "ROBOT"), ("PC/UDP", "PC")]:
            tk.Button(
                menu_strip, text=m_txt, bg="#dbe9ec", fg="#1f4954", relief=tk.FLAT,
                font=("Segoe UI", 7, "bold"), padx=4, pady=1,
                command=lambda s=scr: self._set_pendant_screen(s)
            ).pack(side=tk.LEFT, padx=2)

        lcd_mid = tk.Frame(lcd_outer, bg="#f8fafc", height=220)
        lcd_mid.pack(fill=tk.X)
        lcd_mid.pack_propagate(False)

        left_menu = tk.Frame(lcd_mid, bg="#e2e8f0", width=66)
        left_menu.pack(side=tk.LEFT, fill=tk.Y)
        left_menu.pack_propagate(False)

        self.tp_nav_btns = {}
        for title, scr in [("JOB", "JOB"), ("VARIABLE", "VAR"), ("IN/OUT", "IO"), ("ROBOT", "ROBOT"), ("SETUP/PC", "PC")]:
            b = tk.Button(
                left_menu, text=title, bg="#f1f5f9", fg="#0f172a", font=("Segoe UI", 7, "bold"),
                relief=tk.GROOVE, bd=1, pady=5, command=lambda s=scr: self._set_pendant_screen(s)
            )
            b.pack(fill=tk.X, padx=2, pady=2)
            self.tp_nav_btns[scr] = b

        self.lcd_content = tk.Frame(lcd_mid, bg="#fafbfc")
        self.lcd_content.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_lcd_pages(self.lcd_content)

        self.buf_bar = tk.Frame(lcd_outer, bg="#f5f3ea", pady=2)
        self.buf_bar.pack(fill=tk.X)
        self.lbl_tp_buffer = tk.Label(self.buf_bar, text="=> NOP", bg="#f5f3ea", fg="#1e293b", font=("Consolas", 8), anchor="w")
        self.lbl_tp_buffer.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        tk.Button(self.buf_bar, text="RESET", bg="#e2e8f0", fg="#334155", font=("Segoe UI", 7, "bold"),
                  relief=tk.GROOVE, bd=1, command=self._on_reset_alarm).pack(side=tk.RIGHT, padx=3)

        kp = tk.Frame(body, bg="#232c3b")
        kp.pack(fill=tk.BOTH, expand=True, pady=(2, 0))
        for c in range(6):
            kp.columnconfigure(c, weight=1, uniform="kpcol")

        def mk_key(r, c, txt, cmd=None, bg="#e5e7eb", fg="#111827", rowspan=1):
            b = tk.Button(kp, text=txt, bg=bg, fg=fg, font=("Segoe UI", 7, "bold"),
                          relief=tk.RAISED, bd=1, pady=2, command=cmd)
            b.grid(row=r, column=c, rowspan=rowspan, sticky="nsew", padx=1.5, pady=1.5)
            return b

        mk_key(0, 0, "MAIN\nMENU", lambda: self._set_pendant_screen("JOB"))
        mk_key(0, 1, "AREA", self._cycle_pendant_screen)
        mk_key(0, 2, "PAGE", self._cycle_pendant_screen)
        mk_key(0, 3, "DIRECT\nOPEN", lambda: self._set_pendant_screen("VAR"))
        mk_key(0, 4, "SELECT", self._on_tp_select)
        mk_key(0, 5, "CANCEL", self._on_reset_alarm)

        mk_key(1, 1, "▲", lambda: self._move_job_cursor(-1))
        mk_key(1, 4, "SHIFT", None, bg="#cbd5e1")
        mk_key(1, 5, "INTER\nLOCK", None, bg="#cbd5e1", rowspan=2)
        mk_key(2, 0, "◄", lambda: self._move_job_cursor(-1))
        mk_key(2, 1, "▼", lambda: self._move_job_cursor(1))
        mk_key(2, 2, "►", lambda: self._move_job_cursor(1))

        mk_key(3, 0, "SERVO ON\nREADY", self._toggle_servo_power, bg="#b9dec6")
        mk_key(3, 1, "ENABLE\n(SPACE)", self._toggle_enable_lock, bg="#b9dec6")
        mk_key(3, 2, "COORD", self._cycle_coord_mode, bg="#dbe9ec")
        mk_key(3, 3, "FAST", lambda: self._change_manual_speed(1))
        mk_key(3, 4, "SLOW", lambda: self._change_manual_speed(-1))
        btn_hi = mk_key(3, 5, "HIGH\nSPEED", None, bg="#cde6d6")
        btn_hi.bind("<ButtonPress-1>", lambda _e: setattr(self, "high_speed_held", True))
        btn_hi.bind("<ButtonRelease-1>", lambda _e: setattr(self, "high_speed_held", False))

        self.axis_btns = []
        axis_pairs = [("S- (A)", "S+ (Q)"), ("L- (S)", "L+ (W)"), ("U- (D)", "U+ (E)"),
                      ("R- (F)", "R+ (R)"), ("B- (G)", "B+ (T)"), ("T- (H)", "T+ (Y)")]
        right_rows = [
            [("INFORM\nLIST", lambda: self._set_pendant_screen("JOB")),
             ("TEST\nSTART", self._on_tp_start), ("7", None), ("8", None)],
            [("BWD", lambda: self.ctrl.post(self.ctrl.step_single_instruction, False)),
             ("FWD", lambda: self.ctrl.post(self.ctrl.step_single_instruction, True)), ("4", None), ("5", None)],
            [("DELETE", None), ("INSERT", None), ("1", None), ("2", None)],
            [("MODIFY", self._teach_save_current_point),
             ("ENTER", self._teach_save_current_point), ("0", None), (".", None)],
            [("9", None), ("6", None), ("3", None), ("-", None)],
            [("BACK\nSPACE", None), ("HOME\n0°", lambda: self.ctrl.post(self.ctrl.go_home_robot, self.active_pendant_robot)),
             ("*", None), ("SPACE", None)],
        ]

        for idx_ax, (lbl_neg, lbl_pos) in enumerate(axis_pairs):
            r = 4 + idx_ax
            b_neg = mk_key(r, 0, lbl_neg, bg="#9ca3af")
            b_pos = mk_key(r, 1, lbl_pos, bg="#9ca3af")
            b_neg.bind("<ButtonPress-1>", lambda _e, ax=idx_ax: self._start_jog(ax, -1))
            b_neg.bind("<ButtonRelease-1>", lambda _e: self._stop_jog())
            b_pos.bind("<ButtonPress-1>", lambda _e, ax=idx_ax: self._start_jog(ax, +1))
            b_pos.bind("<ButtonRelease-1>", lambda _e: self._stop_jog())
            self.axis_btns.append((b_neg, b_pos))

            for c_off, (k_txt, k_cmd) in enumerate(right_rows[idx_ax]):
                mk_key(r, 2 + c_off, k_txt, k_cmd)

        btm = tk.Frame(body, bg="#232c3b")
        btm.pack(fill=tk.X, pady=(3, 0))
        tk.Checkbutton(
            btm, text="Khóa Enable (hoặc giữ phím SPACE, phím Q..Y / A..H = Jog)", variable=self.var_enable_lock,
            bg="#232c3b", fg="#e5e7eb", selectcolor="#1f2937", activebackground="#232c3b",
            font=("Segoe UI", 7), command=self._sync_enable_lock
        ).pack(side=tk.LEFT)

    def _build_lcd_pages(self, container):
        self.page_job = tk.Frame(container, bg="#fafbfc")
        self.lbl_job_hdr = tk.Label(self.page_job, text="JOB CONTENT", bg="#cfe2e6", fg="#1f4954",
                                    font=("Consolas", 8, "bold"), anchor="w", padx=4, pady=2)
        self.lbl_job_hdr.pack(fill=tk.X)
        job_scroll = tk.Scrollbar(self.page_job, orient=tk.VERTICAL)
        self.lst_job = tk.Listbox(
            self.page_job, font=("Consolas", 8), bg="#fafbfc", fg="#0f172a",
            selectbackground="#0284c7", selectforeground="white", activestyle="none",
            yscrollcommand=job_scroll.set, bd=0, highlightthickness=0, exportselection=False
        )
        job_scroll.config(command=self.lst_job.yview)
        job_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.lst_job.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)

        self.page_var = tk.Frame(container, bg="#fafbfc")
        tk.Label(self.page_var, text="POSITION VARIABLE (Chọn & nhấn MODIFY để lưu điểm)",
                 bg="#cfe2e6", fg="#1f4954", font=("Segoe UI", 7, "bold"), anchor="w", padx=4).pack(fill=tk.X)
        self.lst_vars = tk.Listbox(self.page_var, font=("Consolas", 8), bd=0, highlightthickness=0, exportselection=False)
        self.lst_vars.pack(fill=tk.BOTH, expand=True, padx=3, pady=2)

        self.page_io = tk.Frame(container, bg="#fafbfc")
        tk.Label(self.page_io, text="IN/OUT STATUS (Nhấp đúp OT#1 / OT#2 để Bật/Tắt)",
                 bg="#cfe2e6", fg="#1f4954", font=("Segoe UI", 7, "bold"), anchor="w", padx=4).pack(fill=tk.X)
        self.lst_io = tk.Listbox(self.page_io, font=("Consolas", 8), bd=0, highlightthickness=0, exportselection=False)
        self.lst_io.pack(fill=tk.BOTH, expand=True, padx=3, pady=2)
        self.lst_io.bind("<Double-Button-1>", self._on_double_click_io)

        self.page_robot = tk.Frame(container, bg="#fafbfc")
        self.lbl_robot_info = tk.Label(self.page_robot, text="", font=("Consolas", 8), bg="#fafbfc", fg="#0f172a",
                                        justify=tk.LEFT, anchor="nw", padx=5, pady=3)
        self.lbl_robot_info.pack(fill=tk.BOTH, expand=True)

        self.page_pc = tk.Frame(container, bg="#f8fafc", padx=5, pady=3)
        tk.Label(self.page_pc, text="BÀI 4: ĐIỀU KHIỂN TỪ PC (UDP 127.0.0.1:10040)",
                 bg="#dbe9ec", fg="#1f4954", font=("Segoe UI", 7, "bold")).grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 3))
        self.pc_entries = {}
        for idx_f, (fname, fdef) in enumerate([("X", "200.0"), ("Y", "0.0"), ("Z", "95.0"),
                                               ("Roll", "180.0"), ("Pitch", "0.0"), ("Yaw", "0.0")]):
            r_f, c_f = 1 + idx_f // 2, (idx_f % 2) * 2
            tk.Label(self.page_pc, text=f"{fname}:", bg="#f8fafc", font=("Segoe UI", 7)).grid(row=r_f, column=c_f, sticky="e")
            ent = tk.Entry(self.page_pc, width=8, font=("Consolas", 8))
            ent.insert(0, fdef)
            ent.grid(row=r_f, column=c_f + 1, padx=2, pady=1, sticky="w")
            self.pc_entries[fname] = ent

        self.var_pc_mov = tk.StringVar(value="MOVJ")
        mov_fr = tk.Frame(self.page_pc, bg="#f8fafc")
        mov_fr.grid(row=4, column=0, columnspan=4, pady=2)
        for mv in ("MOVJ", "MOVL", "MOVI"):
            tk.Radiobutton(mov_fr, text=mv, variable=self.var_pc_mov, value=mv,
                           bg="#f8fafc", font=("Segoe UI", 7, "bold")).pack(side=tk.LEFT, padx=3)

        btn_fr = tk.Frame(self.page_pc, bg="#f8fafc")
        btn_fr.grid(row=5, column=0, columnspan=4, pady=2)
        tk.Button(btn_fr, text="Get Position", bg="#e2e8f0", font=("Segoe UI", 7, "bold"),
                  command=self._pc_get_pos).pack(side=tk.LEFT, padx=2)
        tk.Button(btn_fr, text="Set Position (Chạy)", bg="#2563eb", fg="white",
                  font=("Segoe UI", 7, "bold"), command=self._pc_set_pos).pack(side=tk.LEFT, padx=2)

        self._show_active_lcd_page()

    # ==========================================================================
    # 3. CỘT PHẢI: BẢNG ĐIỀU KHIỂN NHÀ MÁY + KIỂM LỖI OK/NG + AGV + 8 CẢM BIẾN
    # ==========================================================================
    def _build_right_control_panel(self, outer):
        hdr = tk.Frame(outer, bg="#e5e7eb", height=26)
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text="Bảng điều khiển Nhà máy Thông minh", bg="#e5e7eb", fg="#111827",
                 font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=8)

        canvas_r = tk.Canvas(outer, bg="#e9edf1", highlightthickness=0)
        scr_r = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas_r.yview)
        self.right_body = tk.Frame(canvas_r, bg="#e9edf1", padx=8, pady=5)
        self.right_body.bind("<Configure>", lambda _e: canvas_r.configure(scrollregion=canvas_r.bbox("all")))
        win_id = canvas_r.create_window((0, 0), window=self.right_body, anchor="nw")
        canvas_r.bind("<Configure>", lambda e: canvas_r.itemconfig(win_id, width=e.width))
        canvas_r.configure(yscrollcommand=scr_r.set)
        scr_r.pack(side=tk.RIGHT, fill=tk.Y)
        canvas_r.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Khối 1: Mô phỏng, Camera AI & Trạng thái Xe tự hành AGV
        lf_sim = tk.LabelFrame(self.right_body, text="Mô phỏng, Kiểm tra AI & Điều vận AGV", bg="#f3f5f7", fg="#111827",
                               font=("Segoe UI", 8, "bold"), padx=6, pady=4)
        lf_sim.pack(fill=tk.X, pady=(0, 5))
        lf_sim.columnconfigure(0, weight=1)
        lf_sim.columnconfigure(1, weight=1)

        self.btn_pause_resume = tk.Button(
            lf_sim, text="⏸ Tạm dừng", bg="#e5ecf4", fg="#1d4ed8", font=("Segoe UI", 8, "bold"),
            relief=tk.GROOVE, pady=2, command=self._toggle_sim_pause
        )
        self.btn_pause_resume.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=2)

        f_spd = tk.Frame(lf_sim, bg="#f3f5f7")
        f_spd.grid(row=0, column=1, sticky="ew", pady=2)
        tk.Label(f_spd, text="Tốc độ:", bg="#f3f5f7", font=("Segoe UI", 8)).pack(side=tk.LEFT)
        cb_spd = ttk.Combobox(f_spd, textvariable=self.var_speed, values=["0.5x", "1x", "2x", "3x"],
                              state="readonly", width=6)
        cb_spd.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))
        cb_spd.bind("<<ComboboxSelected>>", self._on_speed_change)

        tk.Button(lf_sim, text="↺ Đặt lại cảnh", bg="#fafbfc", fg="#111827", font=("Segoe UI", 8),
                  relief=tk.GROOVE, pady=2, command=self._on_reset_scene).grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=2)

        f_vw = tk.Frame(lf_sim, bg="#f3f5f7")
        f_vw.grid(row=1, column=1, sticky="ew", pady=2)
        tk.Label(f_vw, text="Góc nhìn:", bg="#f3f5f7", font=("Segoe UI", 8)).pack(side=tk.LEFT)
        cb_vw = ttk.Combobox(f_vw, textvariable=self.var_view, values=list(self.VIEW_PRESETS.keys()),
                             state="readonly", width=13)
        cb_vw.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))
        cb_vw.bind("<<ComboboxSelected>>", lambda _e: self._set_camera_preset(self.var_view.get()))

        self.lbl_sim_time = tk.Label(
            lf_sim, text="TG: 0.0s | Hộp thiếc: 0/4 | Lon đồ hộp: 0/4 | Phế phẩm NG: 0 | Kho AGV: 0 thùng",
            bg="#f3f5f7", fg="#334155", font=("Segoe UI", 7, "bold"), anchor="w"
        )
        self.lbl_sim_time.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        self.lbl_vision_ai = tk.Label(
            lf_sim, text="📷 Camera AI: Chờ kiểm tra viền mí (OK/NG & Hộp Thiếc/Lon Đồ Hộp)...",
            bg="#e1ecf4", fg="#0369a1", font=("Segoe UI", 8, "bold"), anchor="w", padx=5, pady=2
        )
        self.lbl_vision_ai.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        self.lbl_agv_state = tk.Label(
            lf_sim, text="🤖 Xe tự hành AGV: Đang trực tại Trạm Sạc (Chờ thùng đầy 4/4)",
            bg="#e2efe9", fg="#047857", font=("Segoe UI", 8, "bold"), anchor="w", padx=5, pady=2
        )
        self.lbl_agv_state.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        # Khối 2: Hiển thị 3D
        lf_disp = tk.LabelFrame(self.right_body, text="Hiển thị 3D", bg="#f3f5f7", fg="#111827",
                                font=("Segoe UI", 8, "bold"), padx=6, pady=3)
        lf_disp.pack(fill=tk.X, pady=(0, 5))
        tk.Checkbutton(lf_disp, text="Quỹ đạo TCP đã đi", variable=self.var_show_trail,
                       bg="#f3f5f7", font=("Segoe UI", 8)).grid(row=0, column=0, sticky="w")
        tk.Checkbutton(lf_disp, text="Quỹ đạo dự kiến + đích", variable=self.var_show_planned,
                       bg="#f3f5f7", font=("Segoe UI", 8)).grid(row=0, column=1, sticky="w")
        tk.Checkbutton(lf_disp, text="Tia Laser & Đèn Cảm biến", variable=self.var_show_beams,
                       bg="#f3f5f7", font=("Segoe UI", 8)).grid(row=1, column=0, sticky="w")
        tk.Checkbutton(lf_disp, text="Nhãn chữ trong cảnh", variable=self.var_show_labels,
                       bg="#f3f5f7", font=("Segoe UI", 8)).grid(row=1, column=1, sticky="w")
        tk.Checkbutton(
            lf_disp, text="Nhà xưởng 3D (Sàn Epoxy, Line AGV, Kệ Kho, Tủ YRC & Andon)",
            variable=self.var_show_factory, bg="#f3f5f7", fg="#0f766e", font=("Segoe UI", 8, "bold"),
            command=lambda: self.viewport.set_floor_grid_level(self.var_show_factory.get())
        ).grid(row=2, column=0, columnspan=2, sticky="w")

        bot_d = tk.Frame(lf_disp, bg="#f3f5f7")
        bot_d.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        tk.Button(bot_d, text="Xóa quỹ đạo", bg="#fafbfc", relief=tk.GROOVE, font=("Segoe UI", 8),
                  command=lambda: self.ctrl.post(self.ctrl.clear_trails)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(bot_d, text="📦 Thư viện STL", bg="#e5ecf4", fg="#1e40af", relief=tk.GROOVE,
                  font=("Segoe UI", 8, "bold"), command=self._open_stl_manager_dialog).pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(bot_d, text="■ R1", fg="#ea580c", bg="#f3f5f7", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=1)
        tk.Label(bot_d, text="■ R2", fg="#c026d3", bg="#f3f5f7", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=1)
        tk.Label(bot_d, text="■ R3", fg="#0284c7", bg="#f3f5f7", font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=1)

        # Khối 3: Thao tác trạm, Kiểm lỗi OK/NG & Điều phối AGV
        lf_act = tk.LabelFrame(self.right_body, text="Thao tác trạm, Lắp nắp, Kiểm lỗi OK/NG & Gọi AGV", bg="#f3f5f7",
                               fg="#111827", font=("Segoe UI", 8, "bold"), padx=6, pady=4)
        lf_act.pack(fill=tk.X, pady=(0, 5))
        lf_act.columnconfigure(0, weight=1)
        lf_act.columnconfigure(1, weight=1)

        tk.Button(lf_act, text="🟨 Thả Hộp Thiếc lên băng", bg="#f4efd8", fg="#854d0e", relief=tk.GROOVE, font=("Segoe UI", 8, "bold"),
                  command=lambda: self.ctrl.post(self.ctrl.spawn_on_conveyor, "box_lid")).grid(row=0, column=0, sticky="ew", padx=(0, 3), pady=1.5)
        tk.Button(lf_act, text="🧴 Thả Chai lên băng", bg="#e0f2fe", fg="#0369a1", relief=tk.GROOVE, font=("Segoe UI", 8, "bold"),
                  command=lambda: self.ctrl.post(self.ctrl.spawn_on_conveyor, "cyl_lid")).grid(row=0, column=1, sticky="ew", padx=(3, 0), pady=1.5)

        tk.Button(lf_act, text="🔄 Cấp lô Phôi rỗng (A1–A3)", bg="#fafbfc", relief=tk.GROOVE, font=("Segoe UI", 8),
                  command=lambda: self.ctrl.post(self.ctrl.spawn_mixed_batch_palette)).grid(row=1, column=0, sticky="ew", padx=(0, 3), pady=1.5)
        tk.Button(lf_act, text="🤖 Xuất thùng & Gọi AGV", bg="#dfeee5", fg="#166534", relief=tk.GROOVE, font=("Segoe UI", 8, "bold"),
                  command=lambda: self.ctrl.post(self.ctrl.dispatch_cartons_now)).grid(row=1, column=1, sticky="ew", padx=(3, 0), pady=1.5)

        # Dòng kiểm soát chất lượng viền mí OK / NG
        ng_fr = tk.Frame(lf_act, bg="#f3f5f7")
        ng_fr.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 1.5))
        tk.Button(
            ng_fr, text="⚠ Gây lỗi NG phôi kế", bg="#f4e0e0", fg="#b91c1c", relief=tk.GROOVE,
            font=("Segoe UI", 7, "bold"), padx=5,
            command=lambda: self.ctrl.post(self.ctrl.trigger_next_weld_ng)
        ).pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(ng_fr, text="Tỷ lệ NG:", bg="#f3f5f7", font=("Segoe UI", 7, "bold")).pack(side=tk.LEFT)
        cb_ng = ttk.Combobox(ng_fr, textvariable=self.var_ng_rate, values=StationController.NG_RATE_MODES, state="readonly", width=18)
        cb_ng.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))
        cb_ng.bind("<<ComboboxSelected>>", lambda _e: self.ctrl.post(self.ctrl.set_ng_rate_mode, self.var_ng_rate.get()))

        slot_fr = tk.Frame(lf_act, bg="#f3f5f7")
        slot_fr.grid(row=3, column=0, columnspan=2, sticky="ew", pady=1)
        for s_lbl, s_id in [("Đặt A1", "A1"), ("Đặt A2", "A2"), ("Đặt A3", "A3")]:
            tk.Button(slot_fr, text=s_lbl, bg="#fafbfc", relief=tk.GROOVE, font=("Segoe UI", 7),
                      command=lambda ss=s_id: self.ctrl.post(self.ctrl.spawn_at_slot, ss)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        tk.Button(slot_fr, text="Xóa hết vật", bg="#fafbfc", relief=tk.GROOVE, font=("Segoe UI", 7),
                  command=lambda: self.ctrl.post(self.ctrl.clear_all_items)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        tk.Checkbutton(
            lf_act, text="Tự cấp lại lô phôi mới (Hộp Thiếc + Lon Đồ Hộp) khi hết A1–A3", variable=self.var_auto_refill,
            bg="#f3f5f7", font=("Segoe UI", 8),
            command=lambda: self.ctrl.post(setattr, self.ctrl, "auto_refill", bool(self.var_auto_refill.get()))
        ).grid(row=4, column=0, columnspan=2, sticky="w")

        tk.Label(lf_act, text="Logic dây chuyền:", bg="#f3f5f7", font=("Segoe UI", 8, "bold")).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(2, 1)
        )
        self.cb_logic = ttk.Combobox(lf_act, textvariable=self.var_logic, values=StationController.LOGIC_MODES, state="readonly")
        self.cb_logic.grid(row=6, column=0, columnspan=2, sticky="ew", pady=1)
        self.cb_logic.bind("<<ComboboxSelected>>", self._on_logic_combo_change)

        ext_fr = tk.Frame(lf_act, bg="#f3f5f7")
        ext_fr.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        tk.Label(ext_fr, text="Trục MP3300:", bg="#f3f5f7", font=("Segoe UI", 7, "bold")).pack(side=tk.LEFT)
        for lbl_ax, ax_n, d_ax in [("A1-", "A1", -15.0), ("A1+", "A1", +15.0),
                                   ("B1-", "B1", -15.0), ("B1+", "B1", +15.0),
                                   ("C1↓", "C1", -8.0),  ("C1↑", "C1", +8.0)]:
            tk.Button(
                ext_fr, text=lbl_ax, bg="#fafbfc", relief=tk.GROOVE, font=("Segoe UI", 7), padx=4,
                command=lambda a=ax_n, dv=d_ax: self.ctrl.post(self.ctrl.jog_external_axis, a, dv)
            ).pack(side=tk.LEFT, padx=1, expand=True, fill=tk.X)

        # Khối 4: CONTROL PANEL
        lf_cp = tk.LabelFrame(self.right_body, text="CONTROL PANEL (I4..I7 → IN#5..8 | Q5=Vuông, Q6=Chai, Q7=NG)",
                              bg="#f3f5f7", fg="#111827", font=("Segoe UI", 8, "bold"), padx=6, pady=4)
        lf_cp.pack(fill=tk.X, pady=(0, 5))
        cp_btns = tk.Frame(lf_cp, bg="#f3f5f7")
        cp_btns.pack(fill=tk.X, pady=(0, 3))
        for txt, cmd in [("START", self._on_cp_start), ("STOP", self._on_cp_stop),
                         ("SERVO_ON", self._toggle_servo_power), ("ROBOT_ON", self._on_reset_alarm)]:
            tk.Button(cp_btns, text=txt, bg="#fafbfc", relief=tk.GROOVE, font=("Segoe UI", 7, "bold"),
                      padx=4, pady=2, command=cmd).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1.5)

        self.cp_sw_vars = [tk.BooleanVar(value=False) for _ in range(8)]
        cp_in_fr = tk.Frame(lf_cp, bg="#f3f5f7")
        cp_in_fr.pack(fill=tk.X)
        for i in range(8):
            tk.Checkbutton(cp_in_fr, text=f"I{i}", variable=self.cp_sw_vars[i], bg="#f3f5f7", font=("Segoe UI", 7),
                           command=lambda idx=i: self._on_cp_switch_toggle(idx)).pack(side=tk.LEFT, expand=True)

        self.cp_led_canvas = tk.Canvas(lf_cp, height=20, bg="#f3f5f7", highlightthickness=0)
        self.cp_led_canvas.pack(fill=tk.X)
        self.cp_leds = []
        self._cp_led_states = [None] * 8
        for i in range(8):
            x0 = 14 + i * 52
            self.cp_led_canvas.create_text(x0, 10, text=f"Q{i}", font=("Segoe UI", 7), fill="#334155")
            self.cp_leds.append(self.cp_led_canvas.create_oval(x0 + 13, 4, x0 + 25, 16, fill="#475569", outline="#1e293b"))

        # Khối 5: I/O BOX
        lf_io = tk.LabelFrame(self.right_body, text="I/O BOX (Q0=Gantry, Q1=S_PAL, Q2=S_DROP, Q3=S_WELD, Q4=S_EXIT)",
                              bg="#f3f5f7", fg="#111827", font=("Segoe UI", 8, "bold"), padx=6, pady=4)
        lf_io.pack(fill=tk.X, pady=(0, 5))
        self.io_sw_vars = [tk.BooleanVar(value=False) for _ in range(8)]
        io_in_fr = tk.Frame(lf_io, bg="#f3f5f7")
        io_in_fr.pack(fill=tk.X)
        for i in range(8):
            tk.Checkbutton(io_in_fr, text=f"I{i}", variable=self.io_sw_vars[i], bg="#f3f5f7", font=("Segoe UI", 7),
                           command=lambda idx=i: self._on_io_switch_toggle(idx)).pack(side=tk.LEFT, expand=True)

        self.io_led_canvas = tk.Canvas(lf_io, height=20, bg="#f3f5f7", highlightthickness=0)
        self.io_led_canvas.pack(fill=tk.X)
        self.io_leds = []
        self._io_led_states = [None] * 8
        for i in range(8):
            x0 = 14 + i * 52
            self.io_led_canvas.create_text(x0, 10, text=f"Q{i}", font=("Segoe UI", 7), fill="#334155")
            self.io_leds.append(self.io_led_canvas.create_oval(x0 + 13, 4, x0 + 25, 16, fill="#475569", outline="#1e293b"))

        # Khối 6: Bảng Giám sát 8 Cảm biến Nhận biết Vật & Hành trình trục
        lf_sens = tk.LabelFrame(self.right_body, text="Cảm biến Nhận biết Vật, AI OK/NG & Hành trình Trục",
                                bg="#f3f5f7", fg="#111827", font=("Segoe UI", 8, "bold"), padx=4, pady=3)
        lf_sens.pack(fill=tk.X)

        cols = ("name", "state", "desc")
        self.tree_sens = ttk.Treeview(lf_sens, columns=cols, show="headings", height=8)
        self.tree_sens.heading("name", text="Cảm biến")
        self.tree_sens.heading("state", text="Trạng thái")
        self.tree_sens.heading("desc", text="Vị trí / Chức năng nhận biết")
        self.tree_sens.column("name", width=88, anchor="w")
        self.tree_sens.column("state", width=78, anchor="center")
        self.tree_sens.column("desc", width=268, anchor="w")
        self.tree_sens.pack(fill=tk.X)

        init_rows = [
            ("S_PAL", "OFF", "DI_13 Khay cấp A1-A3 có phôi chờ"),
            ("S_IN_DROP", "OFF", f"DI_14 Đầu băng tải (Y={P.Y_DROP:.0f}) nhận hộp"),
            ("S_WELD", "OFF", f"DI_15 Laser Trạm Viền Mí R2 (Y=+{P.Y_WELD:.0f})"),
            ("S_EXIT", "OFF", f"DI_07 Dừng chờ R3 kiểm & gắp (Y=+{P.Y_EXIT:.0f})"),
            ("CAM_AI", "WAIT", "Camera AI kiểm tra OK/NG & Hộp/Lon"),
            ("S_PART_R3", "OFF", "OT#6 Đầu kẹp R3 phân loại & đóng thùng"),
            ("S_ROT_PART", "OFF", "DI_08 Tiệm cận có phôi Mâm xoay A1"),
            ("S_HOME_A", "ON", "DI_10 Gốc A1 | Trục Gantry B1/C1"),
        ]
        self.sensor_iids = [self.tree_sens.insert("", tk.END, values=r) for r in init_rows]
        self._last_sens_vals = [None] * len(init_rows)

    # ==========================================================================
    # 4. PHÍM TẮT BÀN PHÍM (Q..Y / A..H = JOG, SPACE = ENABLE, +/- = ZOOM)
    # ==========================================================================
    def _bind_keyboard_shortcuts(self):
        self.root.bind_all("<KeyPress>", self._on_key_press, add="+")
        self.root.bind_all("<KeyRelease>", self._on_key_release, add="+")

    def _is_typing_entry(self, widget):
        try:
            return widget.winfo_class() in ("Entry", "TEntry", "Text")
        except Exception:
            return False

    def _on_key_press(self, e):
        if self._is_typing_entry(e.widget):
            return
        k = (e.keysym or "").lower()
        if k in ("plus", "equal", "kp_add"):
            self.viewport.adjust_zoom(1.14)
            return
        if k in ("minus", "underscore", "kp_subtract"):
            self.viewport.adjust_zoom(1.0 / 1.14)
            return
        if k == "space":
            if "space" not in self._keys_down:
                self._keys_down["space"] = True
                self.var_enable_lock.set(True)
                self._sync_enable_lock()
            return
        if k in KEY_JOG_MAP:
            tmr = self._key_release_timers.pop(k, None)
            if tmr is not None:
                self.root.after_cancel(tmr)
                return
            if k not in self._keys_down:
                ax, d = KEY_JOG_MAP[k]
                self._keys_down[k] = (ax, d)
                btn_pair = self.axis_btns[ax]
                (btn_pair[0] if d < 0 else btn_pair[1]).config(relief=tk.SUNKEN, bg="#7dd3fc")
                self._start_jog(ax, d)

    def _on_key_release(self, e):
        k = (e.keysym or "").lower()
        if k in self._keys_down and k != "space":
            if k not in self._key_release_timers:
                self._key_release_timers[k] = self.root.after(35, lambda kk=k: self._finish_key_release(kk))

    def _finish_key_release(self, k):
        self._key_release_timers.pop(k, None)
        v = self._keys_down.pop(k, None)
        if v is not None:
            ax, d = v
            btn_pair = self.axis_btns[ax]
            (btn_pair[0] if d < 0 else btn_pair[1]).config(relief=tk.RAISED, bg="#9ca3af")
            rem = [val for key, val in self._keys_down.items() if key != "space"]
            if rem:
                self._start_jog(rem[0][0], rem[0][1])
            else:
                self._stop_jog()

    # ==========================================================================
    # 5. XỬ LÝ SỰ KIỆN ĐIỀU KHIỂN
    # ==========================================================================
    def _switch_pendant_robot(self, idx):
        self.active_pendant_robot = int(idx)
        r_tag = ("R1", "R2", "R3")[self.active_pendant_robot]
        self.lbl_dock_tp.config(text=f"Teach pendant {r_tag}")
        self.lbl_yrc_title.config(text=f"YRC1000micro — {r_tag}")
        self.btn_sel_r1.config(bg="#ea580c" if idx == 0 else "#cbd5e1", fg="white" if idx == 0 else "#111827")
        self.btn_sel_r2.config(bg="#c026d3" if idx == 1 else "#cbd5e1", fg="white" if idx == 1 else "#111827")
        self.btn_sel_r3.config(bg="#0284c7" if idx == 2 else "#cbd5e1", fg="white" if idx == 2 else "#111827")
        self._last_job_sig = None

    def _set_pendant_mode(self, mode):
        def _apply():
            self.ctrl.pendant_mode = mode
            if mode == "TEACH":
                self.ctrl.sim_running = False
        self.ctrl.post(_apply)

    def _toggle_estop(self):
        def _apply():
            self.ctrl.estop_active = not self.ctrl.estop_active
            if self.ctrl.estop_active:
                self.ctrl.servo_on = False
        self.ctrl.post(_apply)

    def _toggle_servo_power(self):
        def _apply():
            if not self.ctrl.estop_active:
                self.ctrl.servo_on = not self.ctrl.servo_on
        self.ctrl.post(_apply)

    def _toggle_enable_lock(self):
        self.var_enable_lock.set(not self.var_enable_lock.get())
        self._sync_enable_lock()

    def _sync_enable_lock(self):
        val = bool(self.var_enable_lock.get())
        self.ctrl.post(setattr, self.ctrl, "enable_locked", val)

    def _on_tp_start(self):
        def _apply():
            if not self.ctrl.estop_active:
                self.ctrl.reset_alarm()
                self.ctrl.servo_on = True
                if self.ctrl.pendant_mode == "TEACH":
                    self.ctrl.pendant_mode = "PLAY"
                self.ctrl.sim_running = True
        self.ctrl.post(_apply)

    def _on_tp_hold(self):
        self.ctrl.post(setattr, self.ctrl, "sim_running", False)

    def _on_cp_start(self):
        self._on_tp_start()
        self.ctrl.post(setattr, self.ctrl, "conv_running", True)

    def _on_cp_stop(self):
        def _apply():
            self.ctrl.sim_running = False
            self.ctrl.conv_running = False
        self.ctrl.post(_apply)

    def _on_reset_alarm(self):
        def _apply():
            self.ctrl.estop_active = False
            self.ctrl.servo_on = True
            self.ctrl.reset_alarm()
        self.ctrl.post(_apply)

    def _cycle_coord_mode(self):
        modes = ["JOINT", "CART", "TOOL", "USER"]
        snap = self.ctrl.get_snapshot()
        cur = modes.index(snap["coord_mode"]) if snap else 0
        nxt = modes[(cur + 1) % len(modes)]
        self.ctrl.post(setattr, self.ctrl, "coord_mode", nxt)

        j_lbls = [("S- (A)", "S+ (Q)"), ("L- (S)", "L+ (W)"), ("U- (D)", "U+ (E)"),
                  ("R- (F)", "R+ (R)"), ("B- (G)", "B+ (T)"), ("T- (H)", "T+ (Y)")]
        c_lbls = [("X- (A)", "X+ (Q)"), ("Y- (S)", "Y+ (W)"), ("Z- (D)", "Z+ (E)"),
                  ("Rx-(F)", "Rx+(R)"), ("Ry-(G)", "Ry+(T)"), ("Rz-(H)", "Rz+(Y)")]
        use = j_lbls if nxt == "JOINT" else c_lbls
        for (bn, bp), (ln, lp) in zip(self.axis_btns, use):
            bn.config(text=ln)
            bp.config(text=lp)

    def _change_manual_speed(self, delta):
        levels = ["INCH", "SLOW", "MED", "FAST"]
        snap = self.ctrl.get_snapshot()
        cur = levels.index(snap["manual_speed"]) if (snap and snap["manual_speed"] in levels) else 2
        nxt = levels[max(0, min(len(levels) - 1, cur + delta))]
        self.ctrl.post(setattr, self.ctrl, "manual_speed", nxt)

    def _start_jog(self, axis_idx, direction):
        self.ctrl.post(self.ctrl.set_jog_state, self.active_pendant_robot, axis_idx, direction, self.high_speed_held)

    def _stop_jog(self):
        self.ctrl.post(self.ctrl.set_jog_state, self.active_pendant_robot, 0, 0, False)

    def _set_pendant_screen(self, scr):
        self.pendant_screen = scr
        self._last_job_sig = None
        self._show_active_lcd_page()

    def _cycle_pendant_screen(self):
        order = ["JOB", "VAR", "IO", "ROBOT", "PC"]
        nxt = order[(order.index(self.pendant_screen) + 1) % len(order)]
        self._set_pendant_screen(nxt)

    def _show_active_lcd_page(self):
        for p in (self.page_job, self.page_var, self.page_io, self.page_robot, self.page_pc):
            p.pack_forget()
        for s_key, b_nav in self.tp_nav_btns.items():
            b_nav.config(bg="#bfdbfe" if s_key == self.pendant_screen else "#f1f5f9")
        {"JOB": self.page_job, "VAR": self.page_var, "IO": self.page_io,
         "ROBOT": self.page_robot, "PC": self.page_pc}[self.pendant_screen].pack(fill=tk.BOTH, expand=True)

    def _move_job_cursor(self, delta):
        if self.pendant_screen == "JOB" and self.lst_job.size() > 0:
            sel = self.lst_job.curselection()
            cur = sel[0] if sel else 0
            nxt = max(0, min(self.lst_job.size() - 1, cur + delta))
            self.lst_job.selection_clear(0, tk.END)
            self.lst_job.selection_set(nxt)
            self.lst_job.see(nxt)

    def _on_tp_select(self):
        if self.pendant_screen == "IO":
            self._on_double_click_io(None)

    def _on_double_click_io(self, _event):
        sel = self.lst_io.curselection()
        if not sel:
            return
        row = sel[0]
        if row in (9, 10):
            out_idx = 1 if row == 9 else 2
            def _tog():
                self.ctrl.r_out[out_idx] = not self.ctrl.r_out[out_idx]
            self.ctrl.post(_tog)

    def _teach_save_current_point(self):
        idx_r = self.active_pendant_robot
        sel_idx = self.lst_vars.curselection()[0] if (self.pendant_screen == "VAR" and self.lst_vars.curselection()) else 0

        def _save():
            rob = self.ctrl._get_robot_by_idx(idx_r)
            q_now = self.ctrl._get_q_by_idx(idx_r)
            p_dict = (self.ctrl.p_vars_r1, self.ctrl.p_vars_r2, self.ctrl.p_vars_r3)[idx_r]
            keys = list(p_dict.keys())
            k = keys[min(sel_idx, len(keys) - 1)]
            p_dict[k] = rob.get_tcp_pose_base(q_now)

        self.ctrl.post(_save)
        self._last_job_sig = None

    def _pc_get_pos(self):
        snap = self.ctrl.get_snapshot()
        if not snap:
            return
        idx_r = self.active_pendant_robot
        rob = self.ctrl._get_robot_by_idx(idx_r)
        q_now = snap[("q1", "q2", "q3")[idx_r]]
        pose = rob.get_tcp_pose_base(q_now)
        for fname, val in zip(("X", "Y", "Z", "Roll", "Pitch", "Yaw"), pose):
            ent = self.pc_entries[fname]
            ent.delete(0, tk.END)
            ent.insert(0, f"{val:.1f}")

    def _pc_set_pos(self):
        try:
            vals = [float(self.pc_entries[k].get()) for k in ("X", "Y", "Z", "Roll", "Pitch", "Yaw")]
        except ValueError:
            messagebox.showwarning("Dữ liệu không hợp lệ", "Vui lòng nhập số thực hợp lệ.")
            return
        self.ctrl.post(self.ctrl.move_robot_to_cartesian_cmd, self.active_pendant_robot, vals, self.var_pc_mov.get())

    def _toggle_sim_pause(self):
        def _apply():
            self.ctrl.sim_running = not self.ctrl.sim_running
            if self.ctrl.sim_running and self.ctrl.pendant_mode == "TEACH":
                self.ctrl.pendant_mode = "PLAY"
        self.ctrl.post(_apply)

    def _on_speed_change(self, _event=None):
        mult = float(self.var_speed.get().replace("x", ""))
        self.ctrl.post(setattr, self.ctrl, "speed_mult", mult)

    def _set_camera_preset(self, preset_name):
        if preset_name in self.VIEW_PRESETS:
            self.var_view.set(preset_name)
            elev, azim, tgt, zm = self.VIEW_PRESETS[preset_name]
            self.viewport.set_view_preset(elev, azim, tgt, zm)

    def _select_logic_mode_by_idx(self, idx):
        self.var_logic.set(StationController.LOGIC_MODES[idx])
        self._last_job_sig = None
        self.ctrl.post(self.ctrl.set_logic_mode, idx)

    def _on_logic_combo_change(self, _event=None):
        idx = StationController.LOGIC_MODES.index(self.var_logic.get())
        self._select_logic_mode_by_idx(idx)

    def _on_reset_scene(self):
        self._last_job_sig = None
        self.ctrl.post(self.ctrl.reset_scene)

    def _on_cp_switch_toggle(self, idx):
        val = bool(self.cp_sw_vars[idx].get())
        def _set():
            self.ctrl.cp_in[idx] = val
        self.ctrl.post(_set)

    def _on_io_switch_toggle(self, idx):
        val = bool(self.io_sw_vars[idx].get())
        def _set():
            self.ctrl.io_in[idx] = val
            if idx == 0 and val:
                self.ctrl.r_in[2] = False
                self.ctrl.io_out[0] = False
            if idx == 7 and val:
                self.ctrl.estop_active = False
                self.ctrl.servo_on = True
                self.ctrl.reset_alarm()
        self.ctrl.post(_set)

    def _show_help_dialog(self):
        msg = (
            "CHU TRÌNH NHÀ MÁY THÔNG MINH KHÉP KÍN (MODE 0):\n"
            "1. R1 gắp thân phôi thiếc (Hộp Thiếc / Lon Đồ Hộp) từ Palette A1–A3 đặt lên Mâm xoay A1.\n"
            "2. Mâm xoay A1 quay 180° đưa thân rỗng vào vị trí lắp; Gantry B1–C1 lấy nắp bạc từ Ổ cấp nắp dập khít lên thân rồi cấp lên Băng tải.\n"
            "3. R2 tự động viền mí kín nắp 4 cạnh (MOVL) cho hộp thiếc hoặc đường tròn 360° (MOVC) cho lon đồ hộp.\n"
            "4. Camera AI kiểm tra đồng thời Chất lượng đường viền mí (OK/NG) & Hình dạng (Hộp Thiếc/Lon Đồ Hộp):\n"
            "   • Lỗi NG -> R3 gắp thả ngay vào Thùng Phế Phẩm Đỏ (NG).\n"
            "   • Đạt OK -> R3 xếp riêng vào Thùng Hộp Thiếc (Trái) hoặc Thùng Lon Đồ Hộp (Phải).\n"
            "5. Khi thùng đủ 4/4 SP (hoặc bấm Gọi AGV), Xe tự hành AGV chạy dọc Line từ tới đón thùng đầy chở thẳng về Kệ Kho Thành Phẩm 2 tầng!\n\n"
            "ĐIỀU KHIỂN CAMERA 3D & PHÍM TẮT:\n"
            "• Chuột trái: Xoay 360° | Chuột phải: Kéo dịch Pan | Con lăn / [+][-]: Thu phóng\n"
            "• Phím Q..Y (+) / A..H (-): Jog 6 trục Robot đang chọn trên Teach Pendant."
        )
        messagebox.showinfo("Hướng dẫn vận hành Nhà máy Thông minh 3D", msg)

    def _open_stl_manager_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("Quản lý Thư viện Mô hình CAD .STL (SolidWorks / Yaskawa ROS-Industrial)")
        dlg.geometry("680x440")
        dlg.transient(self.root)

        hdr = tk.Frame(dlg, bg="#244756", pady=6, padx=10)
        hdr.pack(fill=tk.X)
        tk.Label(
            hdr, text="DANH SÁCH MÔ HÌNH CAD .STL ĐANG SỬ DỤNG TRONG NHÀ MÁY (models/stl/)",
            bg="#244756", fg="white", font=("Segoe UI", 9, "bold")
        ).pack(side=tk.LEFT)

        body = ttk.Frame(dlg, padding=8)
        body.pack(fill=tk.BOTH, expand=True)

        cols = ("rel_path", "size_kb")
        tree = ttk.Treeview(body, columns=cols, show="headings", height=13)
        tree.heading("rel_path", text="Đường dẫn file .STL (Mở trực tiếp được bằng SolidWorks)")
        tree.heading("size_kb", text="Dung lượng")
        tree.column("rel_path", width=520, anchor="w")
        tree.column("size_kb", width=110, anchor="e")
        scr = ttk.Scrollbar(body, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scr.set)
        scr.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        for rel_p, sz_s, _full in self.meshes.list_loaded_stl_inventory():
            tree.insert("", tk.END, values=(rel_p, sz_s))

        bot = ttk.Frame(dlg, padding=(8, 4, 8, 8))
        bot.pack(fill=tk.X)

        var_hi = tk.BooleanVar(value=self.meshes.high_detail_stl)
        def _toggle_hi():
            self.meshes.set_stl_detail_level(var_hi.get())
        ttk.Checkbutton(
            bot, text="Dùng lưới Visual STL siêu mịn cho Robot (motomini_visual/*.stl)",
            variable=var_hi, command=_toggle_hi
        ).pack(side=tk.LEFT)

        def _import_user_stl():
            fp = filedialog.askopenfilename(
                parent=dlg,
                title="Chọn file mô hình 3D .STL xuất từ SolidWorks",
                filetypes=[("SolidWorks / CAD STL", "*.stl *.STL"), ("All files", "*.*")]
            )
            if not fp:
                return
            try:
                n_f = self.meshes.add_custom_stl(fp)
                messagebox.showinfo("Nạp STL thành công", f"Đã thêm '{os.path.basename(fp)}' ({n_f} mặt đa giác) vào trạm 3D!", parent=dlg)
            except Exception as exc:
                messagebox.showerror("Lỗi đọc file STL", str(exc), parent=dlg)

        ttk.Button(bot, text="📂 Nạp thêm file .STL từ máy tính...", command=_import_user_stl).pack(side=tk.RIGHT, padx=4)

    # ==========================================================================
    # 6. VÒNG LẶP CẬP NHẬT ĐỒ HỌA 40 FPS
    # ==========================================================================
    def _ui_loop(self):
        now = time.perf_counter()
        dt_real = max(1e-4, now - self._last_frame_t)
        self._last_frame_t = now
        self._fps_ema = 0.88 * self._fps_ema + 0.12 * (1.0 / dt_real)

        snap = self.ctrl.get_snapshot()
        if snap is not None:
            self._update_pendant_from_snap(snap)
            self._update_right_panel_from_snap(snap)
            self._render_fast_3d_from_snap(snap)

        self._ui_tick_job = self.root.after(25, self._ui_loop)

    def _update_pendant_from_snap(self, snap):
        m = snap["pendant_mode"]
        c_msg = snap["contact_msg"]
        idx_r = self.active_pendant_robot
        t_no = ("TOOL 01", "TOOL 02", "TOOL 03")[idx_r]
        hdr_sig = (m, snap["estop"], snap["coord_mode"], snap["manual_speed"], t_no, snap["sim_running"], snap["servo_on"], bool(c_msg))
        if self._last_hdr_sig != hdr_sig:
            self._last_hdr_sig = hdr_sig
            self.btn_mode_remote.config(bg="#22c55e" if m == "REMOTE" else "#9ca3af", fg="white" if m == "REMOTE" else "#111827")
            self.btn_mode_play.config(bg="#22c55e" if m == "PLAY" else "#9ca3af", fg="white" if m == "PLAY" else "#111827")
            self.btn_mode_teach.config(bg="#f59e0b" if m == "TEACH" else "#9ca3af", fg="white" if m == "TEACH" else "#111827")

            self.btn_estop.config(
                text="NHẢ\nE-STOP" if snap["estop"] else "E-STOP",
                bg="#991b1b" if snap["estop"] else "#dc2626"
            )
            self.lbl_tp_coord.config(text=f"G-{snap['coord_mode']}")
            self.lbl_tp_speed.config(text=f"►► {snap['manual_speed']}")
            self.lbl_tp_tool.config(text=t_no)

            if snap["estop"]:
                self.lbl_tp_run.config(text="E-STOP", bg="#dc2626")
            elif c_msg:
                self.lbl_tp_run.config(text="ALM:HIT", bg="#dc2626")
            elif snap["sim_running"] and m != "TEACH":
                self.lbl_tp_run.config(text="RUN", bg="#15803d")
            else:
                self.lbl_tp_run.config(text="STOP", bg="#475569")

            self.lbl_tp_servo.config(
                text="SERVO ON" if snap["servo_on"] else "SERVO OFF",
                bg="#0284c7" if snap["servo_on"] else "#64748b"
            )

        jname = snap[("job_name_r1", "job_name_r2", "job_name_r3")[idx_r]]
        lines = snap[("job_lines_r1", "job_lines_r2", "job_lines_r3")[idx_r]]
        sig = (idx_r, snap["mode_idx"], jname, self.pendant_screen)

        if sig != self._last_job_sig:
            self._last_job_sig = sig
            self._last_cur_line = -1
            self.lbl_job_hdr.config(text=f"JOB CONTENT  J:{jname}  {t_no}")
            self.lst_job.delete(0, tk.END)
            for ln in lines:
                self.lst_job.insert(tk.END, ln)

            p_dict = snap[("p_vars_r1", "p_vars_r2", "p_vars_r3")[idx_r]]
            self.lst_vars.delete(0, tk.END)
            for k, v in p_dict.items():
                self.lst_vars.insert(tk.END, f"{k}: X={v[0]:+6.1f} Y={v[1]:+6.1f} Z={v[2]:+5.1f} Rz={v[5]:+5.1f}")

        if c_msg:
            if self._last_buf_txt != c_msg:
                self._last_buf_txt = c_msg
                self.buf_bar.config(bg="#f4e0e0")
                self.lbl_tp_buffer.config(text=f"⚠ {c_msg}", bg="#f4e0e0", fg="#991b1b")
        else:
            if self._last_buf_txt and self._last_buf_txt.startswith(("R1:", "R2:", "R3:", "Gantry:")):
                self._last_buf_txt = None
                self.buf_bar.config(bg="#f5f3ea")
                self.lbl_tp_buffer.config(bg="#f5f3ea", fg="#1e293b")

            if self.pendant_screen == "JOB" and self.lst_job.size() > 0 and m != "TEACH":
                cur_ln = snap[("job_line_idx_r1", "job_line_idx_r2", "job_line_idx_r3")[idx_r]]
                cur_ln = max(0, min(self.lst_job.size() - 1, cur_ln))
                if cur_ln != self._last_cur_line:
                    self._last_cur_line = cur_ln
                    self.lst_job.selection_clear(0, tk.END)
                    self.lst_job.selection_set(cur_ln)
                    self.lst_job.see(cur_ln)
                    self.lbl_tp_buffer.config(text=f"=> {self.lst_job.get(cur_ln)}")

        if self.pendant_screen == "IO":
            self.lst_io.delete(0, tk.END)
            r_in, r_out, cp_out = snap["r_in"], snap["r_out"], snap["cp_out"]
            in_desc = [
                "IN#(1) [Khay cấp & Mâm xoay A1 sẵn sàng]",
                "IN#(2) [S_WELD Trạm Viền Mí / Mâm xoay]",
                "IN#(3) [S_EXIT Có SP sau viền mí chờ R3]",
                "IN#(4) [S_PART_R1 Cảm biến giữ vật]",
                "IN#(5) [CAM_AI: OK + HỘP THIẾC]",
                "IN#(6) [CAM_AI: OK + CHAI ĐẠT]",
                "IN#(7) [CAM_AI: LỖI VIỀN MÍ NG! / I6]",
                "IN#(8) [Công tắc Panel I7 - Chọn B/C]",
            ]
            for i in range(1, 9):
                st = "● ON " if r_in[i] else "○ OFF"
                self.lst_io.insert(tk.END, f" {st} | {in_desc[i - 1]}")
            self.lst_io.insert(tk.END, "----------------------------------------")
            for oname, oval, odesc in [
                ("OT#(1)", r_out[1], "Kẹp Gripper / Nam châm R1"),
                ("OT#(2)", r_out[2], "Đầu con lăn viền mí nắp thiếc R2 (Seamer)"),
                ("OT#(6)", r_out[6], "Kẹp Gripper Phân loại R3"),
                ("OT#(7)", r_out[7], "Xung kiểm đầy thùng & Gọi AGV"),
                ("OT#(5)", cp_out[5], "Đèn Q5 — Xếp vào Thùng Hộp Thiếc"),
                ("OT#(8)", cp_out[7], "Đèn Q7 — Cảnh báo loại Phế phẩm NG"),
            ]:
                st = "● ON " if oval else "○ OFF"
                self.lst_io.insert(tk.END, f" {st} | {oname} {odesc}")

        elif self.pendant_screen == "ROBOT":
            rob = self.ctrl._get_robot_by_idx(idx_r)
            q_now = snap[("q1", "q2", "q3")[idx_r]]
            pulses = rob.joints_to_pulses(q_now)
            pose_b = rob.get_tcp_pose_base(q_now)
            pose_w = rob.get_tcp_pose_world(q_now)
            txt_lines = [f"=== ĐỘNG HỌC {rob.name} (YRC1000micro) ===", "KHỚP   |  GÓC (deg) | XUNG (Pulse)"]
            for j in range(6):
                txt_lines.append(f" {MotoMini6DOF.JOINT_NAMES[j]} (J{j+1}) | {q_now[j]:+9.2f}  | {pulses[j]:+9d}")
            txt_lines.extend([
                "------------------------------------",
                f"TCP (Hệ Đế {rob.name}):",
                f" X={pose_b[0]:+6.1f}  Y={pose_b[1]:+6.1f}  Z={pose_b[2]:+6.1f} mm",
                f" Rx={pose_b[3]:+5.1f} Ry={pose_b[4]:+5.1f} Rz={pose_b[5]:+5.1f} deg",
                f"TCP (Hệ World Trạm):",
                f" X={pose_w[0]:+6.1f}  Y={pose_w[1]:+6.1f}  Z={pose_w[2]:+6.1f} mm",
            ])
            self.lbl_robot_info.config(text="\n".join(txt_lines))

    def _update_right_panel_from_snap(self, snap):
        if self._last_sim_run_btn != snap["sim_running"]:
            self._last_sim_run_btn = snap["sim_running"]
            self.btn_pause_resume.config(
                text="⏸ Tạm dừng" if snap["sim_running"] else "▶ Tiếp tục",
                fg="#1d4ed8" if snap["sim_running"] else "#15803d"
            )
        sim_txt = (
            f"TG:{snap['sim_time']:4.1f}s | "
            f"Vuông:{snap['packed_sq_in_box']}/{P.CARTON_CAPACITY} | "
            f"Chai:{snap['packed_cyl_in_box']}/{P.CARTON_CAPACITY} | "
            f"NG:{snap['rejected_ng_total']} | "
            f"Kho AGV:{snap['agv_delivered_count']} thùng"
        )
        if self._last_sim_txt != sim_txt:
            self._last_sim_txt = sim_txt
            self.lbl_sim_time.config(text=sim_txt)

        s = snap["sensors"]
        vis_txt = f"📷 {snap['vision_status']}"
        if self._last_vis_txt != vis_txt:
            self._last_vis_txt = vis_txt
            if s.get("S_VISION_NG", False):
                self.lbl_vision_ai.config(text=vis_txt, bg="#f4e0e0", fg="#b91c1c")
            elif s["S_VISION_SQ"]:
                self.lbl_vision_ai.config(text=vis_txt, bg="#dbe9ec", fg="#1d4ed8")
            elif s["S_VISION_CYL"]:
                self.lbl_vision_ai.config(text=vis_txt, bg="#f5e9dc", fg="#c2410c")
            else:
                self.lbl_vision_ai.config(text=vis_txt, bg="#f1f5f9", fg="#334155")

        agv_txt = f"🤖 AGV: {snap['agv_status']}"
        if self._last_agv_txt != agv_txt:
            self._last_agv_txt = agv_txt
            if snap["agv_phase"] == "DOCK_IDLE":
                self.lbl_agv_state.config(text=agv_txt, bg="#e2efe9", fg="#047857")
            elif snap["agv_cargo"] is not None:
                self.lbl_agv_state.config(text=agv_txt, bg="#f4ecd8", fg="#b45309")
            else:
                self.lbl_agv_state.config(text=agv_txt, bg="#e1ecf4", fg="#0369a1")

        for i in range(8):
            if self.cp_sw_vars[i].get() != snap["cp_in"][i]:
                self.cp_sw_vars[i].set(snap["cp_in"][i])
            st_cp = snap["cp_out"][i]
            if st_cp != self._cp_led_states[i]:
                self._cp_led_states[i] = st_cp
                on_col = "#ef4444" if i == 7 else "#22c55e"
                self.cp_led_canvas.itemconfig(self.cp_leds[i], fill=on_col if st_cp else "#475569")

            st_io = snap["io_out"][i]
            if st_io != self._io_led_states[i]:
                self._io_led_states[i] = st_io
                self.io_led_canvas.itemconfig(self.io_leds[i], fill="#f59e0b" if st_io else "#475569")

        if s.get("S_VISION_NG", False):
            cam_st = "✖ LỖI NG!"
        elif s["S_VISION_SQ"]:
            cam_st = "● OK VUÔNG"
        elif s["S_VISION_CYL"]:
            cam_st = "● OK CHAI"
        else:
            cam_st = "○ WAIT"

        rows = [
            ("S_PAL", "● ON" if s["S_PAL"] else "○ OFF", "DI_13 Khay cấp A1-A3 có phôi chờ"),
            ("S_IN_DROP", "● ON" if s["S_IN_DROP"] else "○ OFF", f"DI_14 Đầu băng tải (Y={P.Y_DROP:.0f}) nhận hộp"),
            ("S_WELD", "● ON" if s["S_WELD"] else "○ OFF", f"DI_15 Laser Trạm Viền Mí R2 (Y=+{P.Y_WELD:.0f})"),
            ("S_EXIT", "● ON" if s["S_EXIT"] else "○ OFF", f"DI_07 Dừng chờ R3 kiểm & gắp (Y=+{P.Y_EXIT:.0f})"),
            ("CAM_AI", cam_st, f"OK={snap['completed_count']} | Phế phẩm NG={snap['rejected_ng_total']}"),
            ("S_PART_R3", "● ON" if s["S_PART_R3"] else "○ OFF", f"OT#6 R3 xếp thùng | AGV Kho={snap['agv_delivered_count']}"),
            ("S_ROT_PART", "● ON" if s["S_ROT_PART"] else "○ OFF", "DI_08 Có thân phôi trên Mâm xoay A1"),
            ("S_HOME_A", "● ON" if s["S_HOME_A"] else "○ OFF",
             f"A1={snap['turntable_deg']:.0f}° | B1={snap['b1_mm']:.0f} C1={snap['c1_mm']:.0f}"),
        ]
        for idx_r_s, (iid, vals) in enumerate(zip(self.sensor_iids, rows)):
            if vals != self._last_sens_vals[idx_r_s]:
                self._last_sens_vals[idx_r_s] = vals
                self.tree_sens.item(iid, values=vals)

    def _render_fast_3d_from_snap(self, snap):
        s = snap["sensors"]
        show_fac = bool(self.var_show_factory.get())
        mesh_list = [self.meshes.get_fg_static(show_fac)]
        agv_parts = None
        agv_xy = None

        if show_fac:
            is_alarm = bool(snap["estop"] or snap["contact_msg"] or s.get("S_VISION_NG", False))
            andon_st = "ALARM" if is_alarm else ("RUN" if snap["sim_running"] else "IDLE")
            mesh_list.append(self.meshes.build_andon_tower(andon_st))
            agv_parts = self.meshes.build_agv_posed(snap["agv_pos"], snap["agv_yaw"], snap["agv_cargo"])
            agv_xy = snap["agv_pos"][:2]
            if snap["warehouse_cartons"]:
                mesh_list.extend(self.meshes.build_warehouse_cartons_posed(snap["warehouse_cartons"]))

        mesh_list.extend(self.meshes.build_peripherals_posed(
            snap["turntable_deg"], snap["b1_mm"], snap["c1_mm"], snap["mag2_on"],
            sq_carton_dx=snap["sq_carton_dx"], cyl_carton_dx=snap["cyl_carton_dx"],
            sq_carton_vis=snap.get("sq_carton_vis", True),
            cyl_carton_vis=snap.get("cyl_carton_vis", True),
            gantry_carrying_lid_kind=snap.get("gantry_carrying_lid_kind", ""),
        ))
        if self.var_show_beams.get():
            mesh_list.extend(self.meshes.build_sensor_leds(s))

        r1_tool = "gripper" if snap["mode_idx"] == 0 else "magnet"
        r1_parts, _ = self.meshes.r1_rig.build_posed(self.ctrl.r1, snap["q1"], r1_tool, snap["r_out"][1])
        r2_parts, T_tcp2 = self.meshes.r2_rig.build_posed(self.ctrl.r2, snap["q2"], "welder", snap["r_out"][2])
        r3_parts, _ = self.meshes.r3_rig.build_posed(self.ctrl.r3, snap["q3"], "gripper", snap["r_out"][6])
        mesh_list.extend(r1_parts)
        mesh_list.extend(r2_parts)
        mesh_list.extend(r3_parts)

        polylines = []
        markers = []

        for it_d in snap["items"]:
            has_lid = it_d.get("has_lid", True)
            weld_ok = it_d.get("weld_ok", True)
            mesh_list.append(self.meshes.build_item_posed(
                it_d["pos"], it_d["yaw"], it_d["R_override"], it_d["kind"], it_d["welded"],
                has_lid=has_lid, weld_ok=weld_ok,
            ))
            if it_d["seam_world"] is not None and it_d["state"] == "conveyor":
                if weld_ok:
                    polylines.append((it_d["seam_world"], "#0284c7", 2.8, None))
                else:
                    polylines.append((it_d["seam_world"], "#ef4444", 3.0, (5, 3)))

        if self.var_show_beams.get():
            gates = [
                (P.Y_DROP, s["S_IN_DROP"]),
                (P.Y_CONV_PICK, s["S_CONV"]),
                (P.Y_WELD, s["S_WELD"]),
                (P.Y_EXIT, s["S_EXIT"]),
            ]
            for y_g, triggered in gates:
                beam_pts = np.array([[162.0, y_g, 15.5], [268.0, y_g, 15.5]], dtype=np.float32)
                if triggered:
                    polylines.append((beam_pts, "#ef4444", 2.6, None))
                else:
                    polylines.append((beam_pts, "#22c55e", 1.3, (4, 3)))

            # Chùm tia quét ngoại quan từ Camera AI (164, 345.5, 105) chiếu xuống sản phẩm tại S_EXIT
            cam_lens = np.array([164.0, 345.5, 105.0], dtype=np.float32)
            if s.get("S_VISION_NG", False):
                v_col, v_w, v_dash = "#dc2626", 2.5, None
            elif s["S_VISION_SQ"]:
                v_col, v_w, v_dash = "#0284c7", 2.0, None
            elif s["S_VISION_CYL"]:
                v_col, v_w, v_dash = "#ea580c", 2.0, None
            else:
                v_col, v_w, v_dash = "#06b6d4", 1.1, (3, 3)
            for cx_r, cy_r in [(192.0, P.Y_EXIT - 24.0), (238.0, P.Y_EXIT - 24.0),
                               (238.0, P.Y_EXIT + 24.0), (192.0, P.Y_EXIT + 24.0)]:
                polylines.append((np.array([cam_lens, [cx_r, cy_r, 18.0]], dtype=np.float32), v_col, v_w, v_dash))

        if snap["r_out"][2]:
            tip2 = T_tcp2[:3, 3]
            markers.append((tip2, 7.5, "#eab308", "#ef4444"))
            markers.append((tip2, 3.8, "#ffffff", "#f59e0b"))

        if snap["contact_pt_3d"] is not None:
            cpt = snap["contact_pt_3d"]
            markers.append((cpt, 11.0, "#ef4444", "#7f1d1d"))
            markers.append((cpt, 5.5, "#eab308", "#dc2626"))

        if self.var_show_planned.get():
            if snap["planned_r1"] is not None:
                polylines.append((snap["planned_r1"], "#d97706", 1.4, (4, 3)))
            if snap["planned_r2"] is not None:
                polylines.append((snap["planned_r2"], "#a21caf", 1.4, (4, 3)))
            if snap["planned_r3"] is not None:
                polylines.append((snap["planned_r3"], "#0369a1", 1.4, (4, 3)))
            if snap["target_pt_r1"] is not None:
                markers.append((snap["target_pt_r1"], 4.5, "#ea580c", "#7c2d12"))
            if snap["target_pt_r2"] is not None:
                markers.append((snap["target_pt_r2"], 4.5, "#c026d3", "#581c87"))
            if snap["target_pt_r3"] is not None:
                markers.append((snap["target_pt_r3"], 4.5, "#0284c7", "#0c4a6e"))

        if self.var_show_trail.get():
            if snap["trail_r1"] is not None:
                polylines.append((snap["trail_r1"], "#ea580c", 2.0, None))
            if snap["trail_r2"] is not None:
                polylines.append((snap["trail_r2"], "#c026d3", 2.0, None))
            if snap["trail_r3"] is not None:
                polylines.append((snap["trail_r3"], "#0284c7", 2.0, None))

        labels = None
        if self.var_show_labels.get():
            sq_x = P.BOX_SQ_HOME_XY[0] + snap["sq_carton_dx"]
            cyl_x = P.BOX_CYL_HOME_XY[0] + snap["cyl_carton_dx"]
            if s.get("S_VISION_NG", False):
                cam_lbl, cam_c = "CAM_AI: LỖI NG!", "#dc2626"
            elif s["S_VISION_SQ"]:
                cam_lbl, cam_c = "CAM_AI: OK VUÔNG", "#0284c7"
            elif s["S_VISION_CYL"]:
                cam_lbl, cam_c = "CAM_AI: OK CHAI", "#ea580c"
            else:
                cam_lbl, cam_c = "Camera AI (OK/NG)", "#0f766e"

            labels = [
                ([P.R1_BASE_XYZ[0], P.R1_BASE_XYZ[1], 308.0], "R1 (Gắp phôi rỗng)", "#1e3a8a"),
                ([P.R2_BASE_XYZ[0], P.R2_BASE_XYZ[1], 308.0], "R2 (Viền mí nắp)", "#7e22ce"),
                ([P.R3_BASE_XYZ[0], P.R3_BASE_XYZ[1], 308.0], "R3 (Kiểm OK/NG & Đóng thùng)", "#0369a1"),
                ([126.0, 325.0, 152.0], cam_lbl, cam_c),
                ([P.LID_MAG_XY[0], P.LID_MAG_XY[1] - 32.0, 26.0], "Ổ Cấp Nắp", "#0f766e"),
                ([P.REJECT_BIN_XY[0], P.REJECT_BIN_XY[1], 14.0], f"Thùng NG ({snap['rejected_ng_total']})", "#dc2626"),
                ([sq_x, P.BOX_SQ_HOME_XY[1], 44.0], f"Thùng Hộp Thiếc ({snap['packed_sq_in_box']}/{P.CARTON_CAPACITY})", "#1d4ed8"),
                ([cyl_x, P.BOX_CYL_HOME_XY[1], 44.0], f"Thùng Lon Đồ Hộp ({snap['packed_cyl_in_box']}/{P.CARTON_CAPACITY})", "#b45309"),
                ([25.0, -315.0, 22.0], "S_PAL & Khay A1-C", "#334155"),
                ([288.0, P.Y_WELD, 36.0], "S_WELD", "#dc2626" if s["S_WELD"] else "#0f766e"),
                ([288.0, P.Y_EXIT, 36.0], "S_EXIT", "#dc2626" if s["S_EXIT"] else "#475569"),
                ([P.TT_X, P.TT_Y, 38.0], "Mâm xoay A1", "#334155"),
            ]
            if snap["contact_pt_3d"] is not None:
                cpt = snap["contact_pt_3d"]
                labels.append(([cpt[0], cpt[1], cpt[2] + 24.0], "⚠ CHẠM GIỚI HẠN!", "#dc2626"))
            if show_fac:
                ap = snap["agv_pos"]
                labels.append(([ap[0], ap[1], -152.0], "Xe tự hành AGV", "#0284c7"))
                labels.append(([P.WAREHOUSE_RACK_XY[0], P.WAREHOUSE_RACK_XY[1], 56.0],
                               f"Kệ Kho Thành Phẩm ({snap['agv_delivered_count']} thùng)", "#1e40af"))
                labels.append(([-295.0, 745.0, 372.0], "Đèn Andon", "#334155"))
                labels.append(([825.0, 265.0, 155.0], "Bộ Cấp Nguồn & Điều Áp Viền Mí", "#9a3412"))

        active_sens = [k for k, v in s.items() if v]
        hud_txt = f"FPS: {self._fps_ema:4.0f}  |  Cảm biến ON: {', '.join(active_sens) if active_sens else 'Không'}"
        warn_txt = f"⚠ GIỚI HẠN CHẠM ĐIỂM: {snap['contact_msg']} (Jog ngược chiều hoặc bấm RESET)" if snap["contact_msg"] else ""
        self.viewport.render(
            mesh_list, polylines=polylines, points_markers=markers,
            labels_3d=labels, hud_text=hud_txt, warn_text=warn_txt,
            bg_static_mesh=self.meshes.get_bg_static(show_fac),
            agv_parts=agv_parts, agv_center_xy=agv_xy,
        )

    def _on_close(self):
        if self._ui_tick_job is not None:
            try:
                self.root.after_cancel(self._ui_tick_job)
            except Exception:
                pass
            self._ui_tick_job = None
        self.ctrl.stop_background_loop()
        self.root.destroy()


def main():
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    YaskawaSimulatorApp(root, start_threads=True)
    root.mainloop()


if __name__ == "__main__":
    main()