#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
motionlang.py — Chương trình điều khiển chuyển động trục ngoài MPE720 mẫu cho hệ Mâm xoay A1 & Thanh trượt B1-C1.
"""

DEFAULT_MOTION_PROGRAM = """// Chuong trinh MPE720 (MPM001): Lay phoi Mam xoay A1 (-15, +95) sang Bang tai (215, +95)
VAR;
END_VAR;
ABS;
MOV [A1]90.0;        // Quay mam xoay A1 them 90 do
MOV [B1]-230.0;      // Dua xe truot B1 ve tam mam xoay (X = -15 mm)
MOV [C1]-72.0;       // Ha nam cham C1 cham dung mat tren phoi 14 mm (Z = +14 mm)
// DO_05 = ON (Hut phoi)
MOV [C1]0.0;         // Nang C1 ve vi tri an toan (Z = +86 mm)
MOV [B1]0.0;         // Chuyen B1 sang giua bang tai (X = +215 mm)
MOV [C1]-72.0;       // Ha dat phoi em xuong bang tai
// DO_05 = OFF (Nha phoi)
MOV [C1]0.0;         // Rut C1 len cao
MOV [B1]-230.0;      // Lui B1 khoi vung bang tai ve vi tri cho
END;
"""
