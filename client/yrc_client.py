#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yrc_client.py — Thư viện máy tính giao tiếp với tủ điều khiển YRC1000micro ảo qua UDP High-Speed Ethernet (Bài 4).
"""

import json
import socket


class YRCClient:
    """Client UDP nhẹ kết nối tới HSEServer (mặc định 127.0.0.1:10040)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 10040, timeout: float = 1.0):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(float(timeout))

    def _request(self, payload: dict) -> dict:
        self.sock.sendto(json.dumps(payload).encode("utf-8"), self.addr)
        data, _ = self.sock.recvfrom(4096)
        return json.loads(data.decode("utf-8"))

    def read_position(self, robot: int = 0) -> dict:
        return self._request({"cmd": "READ_POS", "robot": int(robot)})

    def set_servo(self, on: bool = True) -> dict:
        return self._request({"cmd": "SERVO", "on": bool(on)})

    def movj(self, pose_xyz_rpy, robot: int = 0) -> dict:
        return self._request({"cmd": "MOVJ", "robot": int(robot), "pose": list(pose_xyz_rpy)})

    def movl(self, pose_xyz_rpy, robot: int = 0) -> dict:
        return self._request({"cmd": "MOVL", "robot": int(robot), "pose": list(pose_xyz_rpy)})

    def movi(self, delta_xyz_rpy, robot: int = 0) -> dict:
        return self._request({"cmd": "MOVI", "robot": int(robot), "pose": list(delta_xyz_rpy)})

    def go_home(self, robot: int = 0) -> dict:
        return self._request({"cmd": "HOME", "robot": int(robot)})

    def close(self):
        self.sock.close()
