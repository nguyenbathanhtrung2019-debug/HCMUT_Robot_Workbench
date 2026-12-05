#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hse.py — Máy chủ UDP High-Speed Ethernet (cổng mặc định 10040) cho phép ứng dụng máy tính ngoài
(client/yrc_client.py, client/client_gui.py - Bài thí nghiệm 4) đọc tọa độ robot và gửi lệnh MOVJ / MOVL / MOVI.
"""

import json
import socket
import threading


class HSEServer:
    """Máy chủ UDP JSON nhẹ tương thích bài thực hành giao tiếp Ethernet PC - Robot."""

    def __init__(self, station, host: str = "127.0.0.1", port: int = 10040):
        self.station = station
        self.host = host
        self.port = int(port)
        self.sock = None
        self.alive = False
        self.thread = None

    def start(self):
        if self.alive:
            return
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind((self.host, self.port))
            self.sock.settimeout(0.2)
            self.alive = True
            self.thread = threading.Thread(target=self._serve_loop, daemon=True)
            self.thread.start()
        except OSError:
            # Cổng đang bận (ví dụ mở 2 cửa sổ mô phỏng cùng lúc) -> bỏ qua êm để không chặn GUI
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None

    def stop(self):
        self.alive = False
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _serve_loop(self):
        while self.alive and self.sock is not None:
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            reply = self._handle_packet(data)
            try:
                self.sock.sendto(json.dumps(reply).encode("utf-8"), addr)
            except OSError:
                pass

    def _handle_packet(self, raw_bytes: bytes) -> dict:
        try:
            req = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            return {"ok": False, "err": str(exc)}

        cmd = str(req.get("cmd", "")).upper()
        r_idx = int(req.get("robot", 0))
        snap = self.station.get_snapshot()
        if snap is None:
            return {"ok": False, "err": "not_ready"}

        if cmd == "READ_POS":
            rob = self.station._get_robot_by_idx(r_idx)
            q_key = "q1" if r_idx == 0 else ("q2" if r_idx == 1 else "q3")
            q = snap[q_key]
            pose = rob.get_tcp_pose_base(q).tolist()
            pulses = rob.joints_to_pulses(q).tolist()
            return {"ok": True, "pose": pose, "joints": q.tolist(), "pulses": pulses,
                    "servo": snap["servo_on"], "contact": snap["contact_msg"]}
        if cmd == "SERVO":
            on = bool(req.get("on", True))
            self.station.post(self.station.set_servo, on)
            return {"ok": True}
        if cmd in ("MOVJ", "MOVL", "MOVI"):
            pose = req.get("pose", [185.0, 0.0, 150.0, 180.0, 0.0, 0.0])
            self.station.post(self.station.move_robot_to_cartesian_cmd, r_idx, pose, cmd)
            return {"ok": True}
        if cmd == "HOME":
            self.station.post(self.station.go_home_robot, r_idx)
            return {"ok": True}
        return {"ok": False, "err": f"unknown_cmd:{cmd}"}
