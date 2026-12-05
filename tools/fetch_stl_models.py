#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fetch_stl_models.py — Tải các mô hình CAD STL chính hãng của Yaskawa MotoMINI (ROS-Industrial / Yaskawa-Global)
và các thiết bị công nghiệp mã nguồn mở về thư mục `models/stl/`.
"""

import json
import os
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "stl")


def download_url(url: str, dest_path: str) -> bool:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 RobotSim-STL-Fetcher"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
            if len(data) > 80:
                with open(dest_path, "wb") as f:
                    f.write(data)
                print(f"[OK] {os.path.relpath(dest_path, OUT_DIR)} ({len(data)} bytes)")
                return True
    except Exception as exc:
        print(f"[MISS] {url} -> {exc}")
    return False


def fetch_github_tree(repo: str, branch: str, subpath: str, local_subdir: str):
    api_url = f"https://api.github.com/repos/{repo}/contents/{subpath}?ref={branch}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0 RobotSim-STL-Fetcher"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        for item in entries:
            if item.get("type") == "file" and item["name"].lower().endswith((".stl", ".xacro", ".urdf")):
                dest = os.path.join(OUT_DIR, local_subdir, item["name"])
                download_url(item["download_url"], dest)
        return True
    except Exception as exc:
        print(f"[API MISS] {api_url} -> {exc}")
        return False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Thử tải trọn bộ CAD STL chính hãng Yaskawa MotoMINI từ Yaskawa-Global & ros-industrial
    sources = [
        ("Yaskawa-Global/motoman_ros2_support_packages", "master", "motoman_motomini_support/meshes/motomini/visual", "motomini_visual"),
        ("Yaskawa-Global/motoman_ros2_support_packages", "main",   "motoman_motomini_support/meshes/motomini/visual", "motomini_visual"),
        ("ros-industrial/motoman", "noetic-devel", "motoman_motomini_support/meshes/motomini/visual", "motomini_visual"),
        ("ros-industrial/motoman", "kinetic-devel", "motoman_motomini_support/meshes/motomini/visual", "motomini_visual"),
        ("RobinCPC/motoman_motomini", "master", "motoman_motomini_support/meshes/motomini/visual", "motomini_visual"),
    ]
    got_motomini = False
    for repo, br, path, sub in sources:
        if fetch_github_tree(repo, br, path, sub):
            # Lấy thêm collision STL (nhẹ, chuẩn CAD SolidWorks xuất ra) + file xacro để khớp 100% gốc tọa độ!
            fetch_github_tree(repo, br, path.replace("/visual", "/collision"), "motomini_collision")
            fetch_github_tree(repo, br, "motoman_motomini_support/urdf", "motomini_urdf")
            got_motomini = True
            break

    # 2. Tải thêm CAD STL của Đầu kẹp công nghiệp & Băng tải từ kho ROS-Industrial
    extra_trees = [
        ("IFRA-Cranfield/IFRA_ConveyorBelt", "ros2", "conveyorbelt_gazebo/meshes", "conveyor_cad"),
        ("IFRA-Cranfield/IFRA_ConveyorBelt", "main", "conveyorbelt_gazebo/meshes", "conveyor_cad"),
        ("ekorudiawan/rg2_simulation", "master", "rg2_description/meshes/visual", "gripper_cad"),
        ("ros-industrial/robotiq", "noetic-devel", "robotiq_2f_85_gripper_visualization/meshes/visual", "gripper_cad"),
        ("ros-industrial/robotiq", "kinetic-devel", "robotiq_2f_85_gripper_visualization/meshes/collision", "gripper_cad"),
    ]
    for repo, br, path, sub in extra_trees:
        fetch_github_tree(repo, br, path, sub)

    print("Fetch complete! MotoMINI official STL:", got_motomini)


if __name__ == "__main__":
    main()
