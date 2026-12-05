#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
client_gui.py — Ứng dụng máy tính mẫu điều khiển từ xa Robot R1 / R2 qua UDP High-Speed Ethernet (Bài thí nghiệm 4).
Chạy song song khi cửa sổ chính `motomini_6dof_sim.py` đang mở.
"""

import tkinter as tk
from tkinter import ttk, messagebox
from yrc_client import YRCClient


class RemoteClientApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bài 4 — Giao diện Điều khiển Robot qua Ethernet UDP (127.0.0.1:10040)")
        self.root.geometry("460x320")
        self.client = YRCClient()

        frm = ttk.Frame(root, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(frm)
        top.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(top, text="Chọn Robot:").pack(side=tk.LEFT)
        self.var_robot = tk.IntVar(value=0)
        ttk.Radiobutton(top, text="R1 (Gắp)", variable=self.var_robot, value=0).pack(side=tk.LEFT, padx=8)
        ttk.Radiobutton(top, text="R2 (Hàn)", variable=self.var_robot, value=1).pack(side=tk.LEFT, padx=8)
        ttk.Button(top, text="Về Home 0°", command=self._home).pack(side=tk.RIGHT)

        grid = ttk.LabelFrame(frm, text="Tọa độ Descartes hệ Đế (X, Y, Z mm | Rx, Ry, Rz deg)", padding=8)
        grid.pack(fill=tk.X, pady=4)
        self.entries = {}
        defaults = [("X", "185.0"), ("Y", "0.0"), ("Z", "150.0"), ("Rx", "180.0"), ("Ry", "0.0"), ("Rz", "0.0")]
        for idx, (k, v) in enumerate(defaults):
            r, c = idx // 3, (idx % 3) * 2
            ttk.Label(grid, text=f"{k}:").grid(row=r, column=c, padx=4, pady=4, sticky="e")
            e = ttk.Entry(grid, width=9)
            e.insert(0, v)
            e.grid(row=r, column=c + 1, padx=4, pady=4)
            self.entries[k] = e

        btns = ttk.Frame(frm)
        btns.pack(fill=tk.X, pady=8)
        ttk.Button(btns, text="Đọc tọa độ (Get Pos)", command=self._read).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Gửi MOVJ", command=lambda: self._send("MOVJ")).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Gửi MOVL", command=lambda: self._send("MOVL")).pack(side=tk.LEFT, padx=3)

        self.lbl_status = ttk.Label(frm, text="Sẵn sàng kết nối UDP 127.0.0.1:10040", foreground="#1e3a8a")
        self.lbl_status.pack(fill=tk.X, pady=6)

    def _read(self):
        try:
            res = self.client.read_position(self.var_robot.get())
            if res.get("ok"):
                for k, val in zip(("X", "Y", "Z", "Rx", "Ry", "Rz"), res["pose"]):
                    self.entries[k].delete(0, tk.END)
                    self.entries[k].insert(0, f"{val:.1f}")
                self.lbl_status.config(text=f"Đọc thành công | Chạm giới hạn: {res.get('contact') or 'Không'}")
        except Exception as exc:
            messagebox.showwarning("Lỗi kết nối UDP", f"Hãy mở trình mô phỏng chính trước!\nChi tiết: {exc}")

    def _send(self, mode: str):
        try:
            pose = [float(self.entries[k].get()) for k in ("X", "Y", "Z", "Rx", "Ry", "Rz")]
            fn = self.client.movj if mode == "MOVJ" else self.client.movl
            fn(pose, self.var_robot.get())
            self.lbl_status.config(text=f"Đã gửi lệnh {mode} tới R{self.var_robot.get() + 1}!")
        except Exception as exc:
            messagebox.showwarning("Lỗi gửi lệnh", str(exc))

    def _home(self):
        try:
            self.client.go_home(self.var_robot.get())
            self.lbl_status.config(text="Đã gửi lệnh về Home!")
        except Exception as exc:
            messagebox.showwarning("Lỗi", str(exc))


if __name__ == "__main__":
    rt = tk.Tk()
    RemoteClientApp(rt)
    rt.mainloop()
