#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_fps.py — Đo tốc độ dựng hình trung bình (ms/frame & FPS) của toàn bộ giao diện + khung 3D.
"""

import os
import sys
import time
import tkinter as tk
from tkinter import ttk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.gui import YaskawaSimulatorApp


def main():
    root = tk.Tk()
    style = ttk.Style(root)
    if "vista" in style.theme_names():
        style.theme_use("vista")
    app = YaskawaSimulatorApp(root, start_threads=False)
    root.update_idletasks()
    root.update()

    times = []
    for i in range(200):
        app.ctrl.step(0.025)
        if i % 4 == 0:
            app.ctrl._publish_snapshot()
            snap = app.ctrl.get_snapshot()
            t0 = time.perf_counter()
            app._update_pendant_from_snap(snap)
            app._update_right_panel_from_snap(snap)
            app._render_fast_3d_from_snap(snap)
            root.update_idletasks()
            times.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = sum(times) / len(times)
    print(f"Average Frame Time: {avg_ms:.2f} ms (~{1000.0 / avg_ms:.1f} FPS)")
    app._on_close()


if __name__ == "__main__":
    main()
