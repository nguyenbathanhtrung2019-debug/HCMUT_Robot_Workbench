#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inform.py — Chương trình ngôn ngữ INFORM III (YRC1000micro) và biến vị trí P-Variables
cho 3 kịch bản vận hành của trạm thực hành MotoMINI.
"""

import numpy as np


def build_mode_jobs(mode_idx: int):
    """
    Trả về cấu hình biến vị trí (p_vars_r1, p_vars_r2, p_vars_r3) và nội dung JOB INFORM
    cho R1, R2, R3 theo 3 chế độ vận hành đã tinh gọn.
    """
    p_vars_r1 = {
        "P000": np.array([185.0,   0.0, 178.0, 180.0, 0.0, 0.0]),
        "P001": np.array([-52.0, -217.0,  65.0, 180.0, 0.0, 0.0]),
        "P002": np.array([-52.0, -217.0,  -1.0, 180.0, 0.0, 0.0]),
        "P003": np.array([140.0, -110.0, 125.0, 180.0, 0.0, 0.0]),
        "P004": np.array([200.0,  -80.0,  85.0, 180.0, 0.0, 0.0]),
        "P005": np.array([200.0,  -80.0,  18.0, 180.0, 0.0, 0.0]),
    }
    p_vars_r2 = {
        "P000": np.array([185.0,   0.0, 166.0, 180.0, 0.0, 0.0]),
        "P010": np.array([180.0, -27.0,  92.0, 180.0, 0.0, 0.0]),
        "P011": np.array([180.0, -27.0,  35.0, 180.0, 0.0, 0.0]),
        "P012": np.array([180.0, +27.0,  35.0, 180.0, 0.0, 0.0]),
        "P013": np.array([220.0, +27.0,  35.0, 180.0, 0.0, 0.0]),
        "P014": np.array([220.0, -27.0,  35.0, 180.0, 0.0, 0.0]),
    }
    p_vars_r3 = {
        "P000": np.array([175.0,    0.0, 175.0, 180.0, 0.0, 90.0]),
        "P020": np.array([160.0,    0.0,  96.0, 180.0, 0.0, 90.0]),
        "P021": np.array([160.0,    0.0,  25.0, 180.0, 0.0, 90.0]),
        "P022": np.array([ 40.0, -180.0,  98.0, 180.0, 0.0, 90.0]),
        "P023": np.array([ 40.0, -180.0,  16.0, 180.0, 0.0, 90.0]),
        "P024": np.array([ 40.0, +180.0,  98.0, 180.0, 0.0, 90.0]),
        "P025": np.array([ 40.0, +180.0,  18.0, 180.0, 0.0, 90.0]),
    }

    j3_sort_lines = [
        "0000 NOP",
        "0001 'R3: Kiem tra OK/NG + Phan loai & Goi AGV",
        "0002 *LOOP",
        "0003 MOVJ P000 VJ=35.00",
        "0004 WAIT IN#(3)=ON",
        "0005 MOVJ P020 VJ=35.00",
        "0006 MOVL P021 V=100.0 PL=0",
        "0007 DOUT OT#(6) ON",
        "0008 MOVL P020 V=100.0",
        "0009 IF (IN#(7)=ON) THEN",
        "0010   'LOI HAN (NG) -> Thung Phe Pham Do",
        "0011   CALL JOB:DROP_REJECT_NG",
        "0012 ELSEIF (IN#(5)=ON) THEN",
        "0013   'OK HAN VUONG -> Thung Trai (#1)",
        "0014   MOVJ P022 VJ=35.00",
        "0015   MOVL P023 V=85.0 PL=0",
        "0016 ELSE",
        "0017   'OK HAN TRON -> Thung Phai (#2)",
        "0018   MOVJ P024 VJ=35.00",
        "0019   MOVL P025 V=85.0 PL=0",
        "0020 ENDIF",
        "0021 DOUT OT#(6) OFF",
        "0022 MOVL P020 V=100.0",
        "0023 PULSE OT#(7) T=0.30",
        "0024 MOVJ P000 VJ=35.00",
        "0025 JUMP *LOOP",
        "0026 END",
    ]

    if mode_idx == 0:
        j1_name = "R1_CAP_PHOI"
        j1_lines = [
            "0000 NOP",
            "0001 'R1: Gap phoi tu khay Palette len Tram",
            "0002 *LOOP",
            "0003 MOVJ P000 VJ=30.00",
            "0004 WAIT IN#(1)=ON",
            "0005 MOVJ P001 VJ=30.00",
            "0006 MOVL P002 V=100.0 PL=0",
            "0007 DOUT OT#(1) ON",
            "0008 WAIT IN#(4)=ON",
            "0009 MOVL P001 V=100.0",
            "0010 MOVJ P003 VJ=35.00",
            "0011 MOVJ P004 VJ=30.00",
            "0012 MOVL P005 V=80.0 PL=0",
            "0013 DOUT OT#(1) OFF",
            "0014 MOVL P004 V=100.0",
            "0015 PULSE OT#(3) T=0.20",
            "0016 MOVJ P000 VJ=30.00",
            "0017 JUMP *LOOP",
            "0018 END",
        ]
        j2_name = "R2_HAN_NAP"
        j2_lines = [
            "0000 NOP",
            "0001 'R2: Han nap hop vuong MOVL / tru tron MOVC",
            "0002 *LOOP",
            "0003 MOVJ P000 VJ=30.00",
            "0004 WAIT IN#(2)=ON",
            "0005 MOVJ P010 VJ=30.00",
            "0006 MOVL P011 V=80.0 PL=0",
            "0007 DOUT OT#(2) ON",
            "0008 MOVL P012 V=55.0 PL=0",
            "0009 MOVL P013 V=55.0 PL=0",
            "0010 MOVL P014 V=55.0 PL=0",
            "0011 MOVL P011 V=55.0 PL=0",
            "0012 DOUT OT#(2) OFF",
            "0013 MOVL P010 V=100.0",
            "0014 PULSE OT#(4) T=0.20",
            "0015 PULSE OT#(5) T=1.00",
            "0016 MOVJ P000 VJ=30.00",
            "0017 JUMP *LOOP",
            "0018 END",
        ]
        j3_name = "R3_PHANLOAI"
        j3_lines = j3_sort_lines

    elif mode_idx == 1:
        j1_name = "BAI1_PALETTE"
        j1_lines = [
            "0000 NOP",
            "0001 'Bai 1 YC 2.2: Gap A1..A3 xep chong B/C",
            "0002 *LOOP",
            "0003 MOVJ P000 VJ=20.00",
            "0004 WAIT IN#(5..7)=ON",
            "0005 CALL JOB:PICK_SLOT",
            "0006 IF (IN#(8)=OFF) THEN",
            "0007   CALL JOB:PLACE_STACK_B",
            "0008   PULSE OT#(5) T=1.00",
            "0009 ELSE",
            "0010   CALL JOB:PLACE_STACK_C",
            "0011   PULSE OT#(6) T=1.00",
            "0012 ENDIF",
            "0013 MOVJ P000 VJ=20.00",
            "0014 JUMP *LOOP",
            "0015 END",
        ]
        j2_name = "R2_STANDBY"
        j2_lines = ["0000 NOP", "0001 'R2 Cho lenh (Bai 1)", "0002 END"]
        j3_name = "R3_STANDBY"
        j3_lines = ["0000 NOP", "0001 'R3 Cho lenh (Bai 1)", "0002 END"]

    else:
        j1_name = "MAIN_BAI3"
        j1_lines = [
            "0000 NOP",
            "0001 'Bai 2 YC 1.2 / Bai 3 YC 3.2: Gap vat tu",
            "0002 *LOOP",
            "0003 MOVJ P000 VJ=30.00",
            "0004 WAIT IN#(1)=ON",
            "0005 WAIT IN#(2)=OFF",
            "0006 MOVJ P001 VJ=30.00",
            "0007 MOVL P002 V=100.0",
            "0008 DOUT OT#(1) ON",
            "0009 TIMER T=0.30",
            "0010 MOVL P001 V=100.0",
            "0011 MOVJ P003 VJ=30.00",
            "0012 MOVJ P004 VJ=30.00",
            "0013 MOVL P005 V=80.0",
            "0014 DOUT OT#(1) OFF",
            "0015 MOVL P003 V=100.0",
            "0016 PULSE OT#(3) T=0.10",
            "0017 JUMP *LOOP",
            "0018 END",
        ]
        j2_name = "R2_STANDBY"
        j2_lines = ["0000 NOP", "0001 'R2 Cho lenh (Bai 3)", "0002 END"]
        j3_name = "R3_STANDBY"
        j3_lines = ["0000 NOP", "0001 'R3 Cho lenh (Bai 3)", "0002 END"]

    return (
        p_vars_r1, p_vars_r2, p_vars_r3,
        j1_name, j1_lines,
        j2_name, j2_lines,
        j3_name, j3_lines,
    )
