#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yrc.py — Tủ điều khiển robot Yaskawa YRC1000micro ảo: quản lý chế độ (TEACH / PLAY / REMOTE),
Servo ON/OFF, E-STOP, hệ tọa độ Jog (JOINT / CART / TOOL / USER), tín hiệu IN#(1..8) / OT#(1..8) và cảnh báo Alarm.
"""

COORDS = ("JOINT", "CART", "TOOL", "USER")
SPEEDS = ("INCH", "SLOW", "MED", "FAST")


class YRCState:
    """Trạng thái của cụm tủ điều khiển YRC1000micro."""

    def __init__(self):
        self.pendant_mode = "PLAY"   # 'TEACH' | 'PLAY' | 'REMOTE'
        self.estop_active = False
        self.servo_on = True
        self.enable_locked = True
        self.coord_mode = "JOINT"
        self.manual_speed = "MED"
        self.alarm_text = ""

    def raise_alarm(self, msg: str):
        self.alarm_text = str(msg)

    def reset_alarm(self):
        self.alarm_text = ""
