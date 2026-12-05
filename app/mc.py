#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mc.py — Bộ điều khiển chuyển động Yaskawa MP3300 ảo quản lý 3 trục Servo ngoài (A1, B1, C1)
kèm giới hạn hành trình cơ khí cứng (POT / NOT / HOME) và báo lỗi chạm giới hạn (ALM_CRASH).
"""

from .mcmem import MCMemory

ALM_NONE = 0
ALM_OT_POS = 1     # Chạm giới hạn hành trình dương (POT)
ALM_OT_NEG = 2     # Chạm giới hạn hành trình âm (NOT)
ALM_CRASH = 3      # Chạm vật cản / giới hạn va chạm vật lý


class ServoAxis:
    """Trục Servo đơn (xoay hoặc tịnh tiến) có kiểm tra giới hạn hành trình POT / NOT."""

    def __init__(self, name: str, min_lim: float, max_lim: float, home_pos: float = 0.0, is_rotary: bool = False):
        self.name = name
        self.min_lim = float(min_lim)
        self.max_lim = float(max_lim)
        self.home_pos = float(home_pos)
        self.is_rotary = bool(is_rotary)
        self.phys = float(home_pos)
        self.alarm_code = ALM_NONE
        self.alarm_msg = ""

    def clear_alarm(self):
        self.alarm_code = ALM_NONE
        self.alarm_msg = ""

    def set_alarm(self, code: int, msg: str):
        self.alarm_code = int(code)
        self.alarm_msg = str(msg)

    def move_clamped(self, target_val: float) -> float:
        """Di chuyển trục trong phạm vi giới hạn cứng [min_lim, max_lim] (nếu là trục tịnh tiến)."""
        if self.is_rotary:
            self.phys = float(target_val)
            return self.phys
        if target_val < self.min_lim:
            self.phys = self.min_lim
            self.set_alarm(ALM_OT_NEG, f"Trục {self.name} chạm giới hạn âm NOT ({self.min_lim:.1f} mm)")
        elif target_val > self.max_lim:
            self.phys = self.max_lim
            self.set_alarm(ALM_OT_POS, f"Trục {self.name} chạm giới hạn dương POT ({self.max_lim:.1f} mm)")
        else:
            self.phys = float(target_val)
        return self.phys


class MachineControllerMP3300:
    """Bộ điều khiển MP3300 ảo quản lý Mâm xoay A1 và Hệ thanh trượt vuông góc B1 - C1."""

    def __init__(self):
        self.mem = MCMemory()
        self.axis = {
            "A1": ServoAxis("A1", -36000.0, 36000.0, home_pos=0.0, is_rotary=True),
            "B1": ServoAxis("B1", -246.0,     6.0,   home_pos=-10.0, is_rotary=False),
            "C1": ServoAxis("C1",  -84.5,     4.0,   home_pos=0.0,    is_rotary=False),
        }

    def reset_axes(self, b1_init: float = -10.0):
        self.mem.clear()
        self.axis["A1"].phys = 0.0
        self.axis["B1"].phys = float(b1_init)
        self.axis["C1"].phys = 0.0
        for ax in self.axis.values():
            ax.clear_alarm()
