#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ladder.py — Bộ quét logic PLC / Ladder liên động giữa biến tần băng tải J1000, cảm biến quang và Robot.
"""

DEFAULT_LADDER_TEXT = """// Chuong trinh Ladder MP3300 lien dong Bang tai & Cam bien Han nap hop
LD DI_14          // S_IN_DROP phat hien R1 dat hop xuong dau bang
OR DO_00          // Tu giu bien tan J1000
ANDN DI_15        // Dung ngay khi S_WELD phat hien hop chua han tai Tram Han R2
ANDN DI_01        // Khong nhan STOP / E-STOP
OUT DO_00         // Lenh chay bien tan keo bang tai
"""


def evaluate_interlock_lamps(sensors: dict, io_out: list):
    """Ánh xạ trực tiếp trạng thái cảm biến ra dãy đèn giám sát trên I/O Box (DO_24..31)."""
    io_out[1] = bool(sensors.get("S_PAL", False))
    io_out[2] = bool(sensors.get("S_IN_DROP", False))
    io_out[3] = bool(sensors.get("S_WELD", False))
    io_out[4] = bool(sensors.get("S_EXIT", False))
    io_out[5] = bool(sensors.get("S_ROT_PART", False))
    io_out[6] = bool(sensors.get("S_HOME_A", False))
    io_out[7] = bool(sensors.get("S_PART_R1", False))
