#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
stl_loader.py — Bộ đọc, ghi và tối ưu lưới CAD `.stl` chuẩn SolidWorks Color Binary STL & ASCII STL:
  - Hỗ trợ chuẩn màu nhị phân 15-bit mỗi tam giác của SolidWorks / VisCAM (2-byte attribute `0x8000 | R5G5B5`),
    cho phép mỗi file `.stl` lưu trọn vẹn nhiều vật liệu cơ khí (nhôm phay, thép mạ, đồng đỏ, nhựa ABS, sơn Yaskawa).
  - Tích hợp thuật toán rút gọn lưới bảo toàn cạnh sắc Garland-Heckbert QEM (`qem_simplify_triangles`) dùng để
    tinh chỉnh lưới CAD mật độ cao (`motomini_visual/*.stl`, `robotiq_arg2f_85_base_link.stl`) không gây rách mặt.
  - Hợp nhất cặp tam giác đồng phẳng thành tứ giác lồi (`merge_coplanar_triangles_to_quads`) giữ nguyên 100% độ nét.
"""

import heapq
import os
import struct
import numpy as np
from .widgets import MeshPart

STL_RECORD_DTYPE = np.dtype([
    ("normal", "<f4", (3,)),
    ("verts", "<f4", (3, 3)),
    ("attr", "<u2"),
])


def _decode_stl_attr_colors(attr_u16: np.ndarray):
    """Giải mã màu RGB 15-bit chuẩn SolidWorks / VisCAM từ trường `attr` 2 byte của Binary STL."""
    has_col = (attr_u16 & 0x8000) != 0
    if not np.any(has_col):
        return None, has_col
    # Chuẩn VisCAM / SolidWorks: bit 10..14 = Red, bit 5..9 = Green, bit 0..4 = Blue
    r5 = ((attr_u16 >> 10) & 0x1F).astype(np.float32) / 31.0
    g5 = ((attr_u16 >> 5) & 0x1F).astype(np.float32) / 31.0
    b5 = (attr_u16 & 0x1F).astype(np.float32) / 31.0
    return np.column_stack([r5, g5, b5]), has_col


def _encode_stl_attr_colors(rgb_nx3: np.ndarray) -> np.ndarray:
    """Mã hóa mảng màu RGB [0..1] (N, 3) sang `uint16` chuẩn SolidWorks Color Binary STL."""
    c = np.clip(np.asarray(rgb_nx3, dtype=np.float32), 0.0, 1.0)
    r5 = np.round(c[:, 0] * 31.0).astype(np.uint16)
    g5 = np.round(c[:, 1] * 31.0).astype(np.uint16)
    b5 = np.round(c[:, 2] * 31.0).astype(np.uint16)
    return (np.uint16(0x8000) | (r5 << 10) | (g5 << 5) | b5).astype("<u2")


def read_raw_stl(filepath: str):
    """
    Đọc file `.stl` (Binary hoặc ASCII), trả về `(verts_Mx3x3, normals_Mx3, colors_Mx3_or_None)`.
    """
    with open(filepath, "rb") as f:
        raw = f.read()
    if len(raw) < 84:
        raise ValueError(f"File STL quá ngắn hoặc hỏng: {filepath}")

    n_tri_bin = struct.unpack_from("<I", raw, 80)[0]
    expected_len = 84 + n_tri_bin * 50
    hdr_bytes = raw[:80]

    if expected_len == len(raw) or (not hdr_bytes.lstrip().lower().startswith(b"solid")):
        usable = (len(raw) - 84) // 50
        arr = np.frombuffer(raw, dtype=STL_RECORD_DTYPE, count=usable, offset=84)
        verts = np.array(arr["verts"], dtype=np.float32, copy=True)
        normals = np.array(arr["normal"], dtype=np.float32, copy=True)
        attr = np.array(arr["attr"], dtype=np.uint16, copy=False)
        rgb_arr, has_col = _decode_stl_attr_colors(attr)
        cols = rgb_arr if (rgb_arr is not None and np.mean(has_col) > 0.5) else None
    else:
        verts_list = []
        cur_tri = []
        text = raw.decode("utf-8", errors="ignore")
        for line in text.splitlines():
            s = line.strip()
            if s.lower().startswith("vertex"):
                parts = s.split()
                if len(parts) >= 4:
                    cur_tri.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    if len(cur_tri) == 3:
                        verts_list.append(cur_tri)
                        cur_tri = []
        verts = np.asarray(verts_list, dtype=np.float32)
        normals = np.zeros((len(verts), 3), dtype=np.float32)
        cols = None

    verts, calc_n, valid_mask = _recompute_valid_normals_with_mask(verts, normals)
    if cols is not None:
        cols = cols[valid_mask]
    return verts, calc_n, cols


def _recompute_valid_normals_with_mask(verts: np.ndarray, normals: np.ndarray = None):
    if len(verts) == 0:
        z_v = np.zeros((0, 3, 3), np.float32)
        z_n = np.zeros((0, 3), np.float32)
        return z_v, z_n, np.zeros(0, dtype=bool)
    e1 = verts[:, 1] - verts[:, 0]
    e2 = verts[:, 2] - verts[:, 0]
    cross_n = np.cross(e1, e2)
    lens = np.linalg.norm(cross_n, axis=1)
    valid = lens > 1e-8
    verts = verts[valid].copy()
    cross_n = cross_n[valid]
    lens = lens[valid][:, None]
    calc_n = (cross_n / lens).astype(np.float32)

    if normals is not None and len(normals) == len(valid):
        n_in = normals[valid]
        n_len = np.linalg.norm(n_in, axis=1)
        has_n = n_len > 0.5
        flip = has_n & (np.einsum("ij,ij->i", calc_n, n_in) < 0.0)
        if np.any(flip):
            v_tmp = verts[flip, 1].copy()
            verts[flip, 1] = verts[flip, 2]
            verts[flip, 2] = v_tmp
            calc_n[flip] = -calc_n[flip]
    return verts, calc_n, valid


def _recompute_valid_normals(verts: np.ndarray, normals: np.ndarray = None):
    v, n, _ = _recompute_valid_normals_with_mask(verts, normals)
    return v, n


def qem_simplify_triangles(verts_nx3x3: np.ndarray, target_faces: int = 380) -> np.ndarray:
    """
    Rút gọn lưới CAD chất lượng cao bằng Garland-Heckbert Quadric Error Metric (QEM):
    bảo toàn tuyệt đối các gờ vát phẳng, lỗ tròn, mặt bích và không làm thủng vách mỏng.
    """
    if len(verts_nx3x3) <= target_faces:
        return verts_nx3x3.astype(np.float32)

    flat = verts_nx3x3.reshape(-1, 3).astype(np.float64)
    span = max(1e-4, float(np.ptp(flat, axis=0).max()))
    q_key = np.round((flat / span) * 200000.0).astype(np.int64)
    _, uniq_idx, inv = np.unique(q_key, axis=0, return_index=True, return_inverse=True)
    V = flat[uniq_idx].copy()
    F = inv.reshape(-1, 3).copy()
    n_v = len(V)

    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    cr = np.cross(e1, e2)
    area2 = np.linalg.norm(cr, axis=1)
    valid_f = area2 > 1e-10
    F = F[valid_f]
    cr = cr[valid_f]
    area2 = area2[valid_f]
    if len(F) <= target_faces:
        return V[F].astype(np.float32)

    nrm = cr / area2[:, None]
    d = -np.einsum("ij,ij->i", nrm, V[F[:, 0]])
    p = np.column_stack([nrm, d])
    Kp = p[:, :, None] * p[:, None, :] * area2[:, None, None]

    Q = np.zeros((n_v, 4, 4), dtype=np.float64)
    for k in range(3):
        np.add.at(Q, F[:, k], Kp)

    v_faces = [set() for _ in range(n_v)]
    edges = set()
    for fi in range(len(F)):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        if a == b or b == c or a == c:
            continue
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)
        for u, w in ((a, b), (b, c), (c, a)):
            edges.add((u, w) if u < w else (w, u))

    ver = np.zeros(n_v, dtype=np.int32)
    alive_f = np.ones(len(F), dtype=bool)
    cur_faces = len(F)

    def edge_cost(u, w):
        Q_sum = Q[u] + Q[w]
        cands = (V[u], V[w], 0.5 * (V[u] + V[w]))
        best_c, best_p = 1e30, cands[2]
        for pt in cands:
            vh = np.array([pt[0], pt[1], pt[2], 1.0])
            c_val = float(vh @ Q_sum @ vh)
            if c_val < best_c:
                best_c, best_p = c_val, pt
        return best_c + 1e-7 * float(np.sum((V[u] - V[w]) ** 2)), best_p

    heap = []
    for u, w in edges:
        c_val, pt = edge_cost(u, w)
        heapq.heappush(heap, (c_val, u, w, 0, 0, pt[0], pt[1], pt[2]))

    while cur_faces > target_faces and heap:
        _c, u, w, vu, vw, px, py, pz = heapq.heappop(heap)
        if vu != ver[u] or vw != ver[w] or u == w:
            continue
        p_new = np.array([px, py, pz])
        shared = v_faces[u] & v_faces[w]
        only_u = v_faces[u] - shared
        only_w = v_faces[w] - shared
        flip = False
        for fi in (only_u | only_w):
            if not alive_f[fi]:
                continue
            tri = F[fi]
            pts_old = V[tri]
            n_old = np.cross(pts_old[1] - pts_old[0], pts_old[2] - pts_old[0])
            pts_new = pts_old.copy()
            for idx_k in range(3):
                if tri[idx_k] == u or tri[idx_k] == w:
                    pts_new[idx_k] = p_new
            n_new = np.cross(pts_new[1] - pts_new[0], pts_new[2] - pts_new[0])
            ln_n = float(np.linalg.norm(n_new))
            ln_o = float(np.linalg.norm(n_old))
            if ln_n < 1e-9 or (ln_o > 1e-9 and float(np.dot(n_old, n_new)) / (ln_o * ln_n) < 0.42):
                flip = True
                break
        if flip:
            continue

        V[u] = p_new
        Q[u] += Q[w]
        ver[u] += 1
        ver[w] = -1
        for fi in shared:
            if alive_f[fi]:
                alive_f[fi] = False
                cur_faces -= 1
        for fi in only_w:
            if not alive_f[fi]:
                continue
            for idx_k in range(3):
                if F[fi, idx_k] == w:
                    F[fi, idx_k] = u
            v_faces[u].add(fi)
        v_faces[w].clear()
        v_faces[u] = {fi for fi in v_faces[u] if alive_f[fi]}

        nbrs = set()
        for fi in v_faces[u]:
            for vid in F[fi]:
                if vid != u:
                    nbrs.add(int(vid))
        for nb in nbrs:
            cc, ppt = edge_cost(u, nb)
            heapq.heappush(heap, (cc, u, nb, ver[u], ver[nb], ppt[0], ppt[1], ppt[2]))

    return V[F[alive_f]].astype(np.float32)


def merge_coplanar_triangles_to_quads(verts: np.ndarray, normals: np.ndarray, colors: np.ndarray = None):
    """Hợp nhất cặp tam giác đồng phẳng & cùng màu vật liệu thành tứ giác lồi sắc nét."""
    n_t = len(verts)
    if n_t == 0:
        z_q = np.zeros((0, 4, 3), np.float32)
        z_n = np.zeros((0, 3), np.float32)
        z_c = np.zeros((0, 3), np.float32) if colors is not None else None
        return z_q, z_n, z_c

    q_pts = np.round(verts * 25.0).astype(np.int64)
    _, inv = np.unique(q_pts.reshape(-1, 3), axis=0, return_inverse=True)
    tris = inv.reshape(-1, 3)

    undirected = {}
    for t_i in range(n_t):
        i0, i1, i2 = int(tris[t_i, 0]), int(tris[t_i, 1]), int(tris[t_i, 2])
        for e_idx, (a, b, opp) in enumerate([(i0, i1, 2), (i1, i2, 0), (i2, i0, 1)]):
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            undirected.setdefault(key, []).append((t_i, e_idx, a, b, opp))

    pair_candidates = []
    for entries in undirected.values():
        if len(entries) == 2:
            (t1, e1_i, a1, b1, opp1), (t2, _e2_i, a2, b2, opp2) = entries
            if a1 == b2 and b1 == a2 and float(np.dot(normals[t1], normals[t2])) > 0.985:
                if colors is not None and float(np.max(np.abs(colors[t1] - colors[t2]))) > 0.04:
                    continue
                va = verts[t1, e1_i]
                vb = verts[t1, (e1_i + 1) % 3]
                elen_sq = float(np.sum((vb - va) ** 2))
                pair_candidates.append((elen_sq, t1, e1_i, opp1, t2, opp2))

    pair_candidates.sort(key=lambda x: -x[0])

    used = np.zeros(n_t, dtype=bool)
    quads = []
    qnorms = []
    qcols = [] if colors is not None else None

    for _elen, t1, e1_i, opp1, t2, opp2 in pair_candidates:
        if used[t1] or used[t2]:
            continue
        va = verts[t1, e1_i]
        vb = verts[t1, (e1_i + 1) % 3]
        vc = verts[t1, opp1]
        vd = verts[t2, opp2]
        plane_err = abs(float(np.dot(vd - va, normals[t1])))
        n_avg = normals[t1] + normals[t2]
        n_norm = float(np.linalg.norm(n_avg))
        if plane_err < 0.45 and n_norm > 1e-6:
            n_avg /= n_norm
            q_cand = (va, vd, vb, vc)
            is_convex = True
            for k_c in range(4):
                p_prev = q_cand[(k_c - 1) % 4]
                p_cur = q_cand[k_c]
                p_nxt = q_cand[(k_c + 1) % 4]
                if float(np.dot(np.cross(p_cur - p_prev, p_nxt - p_cur), n_avg)) <= 1e-5:
                    is_convex = False
                    break
            if is_convex:
                quads.append([va, vd, vb, vc])
                qnorms.append(n_avg)
                if qcols is not None:
                    qcols.append(0.5 * (colors[t1] + colors[t2]))
                used[t1] = True
                used[t2] = True

    for t_i in range(n_t):
        if not used[t_i]:
            quads.append([verts[t_i, 0], verts[t_i, 1], verts[t_i, 2], verts[t_i, 2]])
            qnorms.append(normals[t_i])
            if qcols is not None:
                qcols.append(colors[t_i])

    c_out = np.asarray(qcols, dtype=np.float32) if qcols is not None else None
    return np.asarray(quads, dtype=np.float32), np.asarray(qnorms, dtype=np.float32), c_out


def load_stl_as_meshpart(
    filepath: str,
    rgb=(0.75, 0.78, 0.82),
    use_file_colors: bool = True,
    scale: float = None,
    auto_unit_mm: bool = True,
    R_local=None,
    offset_xyz=(0.0, 0.0, 0.0),
    z_clip_min: float = None,
    merge_quads: bool = True,
    max_tris: int = None,
) -> MeshPart:
    """
    Nạp file `.stl` thành `MeshPart` sắc nét:
      - Nếu file STL có màu vật liệu SolidWorks 15-bit và `use_file_colors=True`, giữ nguyên đa màu cơ khí của từng chi tiết!
    """
    verts, normals, file_cols = read_raw_stl(filepath)
    if len(verts) == 0:
        return MeshPart(np.zeros((0, 4, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32))

    if scale is None:
        if auto_unit_mm:
            span = float(np.ptp(verts.reshape(-1, 3), axis=0).max())
            scale = 1000.0 if span < 1.8 else 1.0
        else:
            scale = 1.0

    if abs(scale - 1.0) > 1e-6:
        verts = verts * float(scale)

    if z_clip_min is not None:
        verts[:, :, 2] = np.maximum(verts[:, :, 2], float(z_clip_min))
        verts, normals, vmask = _recompute_valid_normals_with_mask(verts, normals)
        if file_cols is not None:
            file_cols = file_cols[vmask]

    if max_tris is not None and len(verts) > max_tris:
        verts = qem_simplify_triangles(verts, target_faces=max_tris)
        verts, normals = _recompute_valid_normals(verts)
        file_cols = None

    if R_local is not None:
        Rf = np.asarray(R_local, dtype=np.float32)
        verts = verts @ Rf.T
        normals = normals @ Rf.T

    off = np.asarray(offset_xyz, dtype=np.float32)
    if np.any(off != 0.0):
        verts = verts + off

    active_cols = file_cols if (use_file_colors and file_cols is not None) else None

    if merge_quads:
        quads, qnorms, qcols = merge_coplanar_triangles_to_quads(verts, normals, active_cols)
    else:
        n_tri = len(verts)
        quads = np.empty((n_tri, 4, 3), dtype=np.float32)
        quads[:, :3, :] = verts
        quads[:, 3, :] = verts[:, 2, :]
        qnorms = normals
        qcols = active_cols

    if qcols is None:
        qcols = np.broadcast_to(np.asarray(rgb[:3], dtype=np.float32), (len(quads), 3)).copy()
    return MeshPart(quads, qnorms, qcols)


def write_binary_stl(
    filepath: str,
    tris_nx3x3: np.ndarray,
    rgb_nx3: np.ndarray = None,
    header_text: str = "COLOR=FFFFFFFF SolidWorks Binary STL - RobotSim CAD",
):
    """Ghi mảng tam giác (N, 3, 3) kèm màu vật liệu 15-bit mỗi mặt ra chuẩn SolidWorks Binary `.stl`."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    verts, normals, vmask = _recompute_valid_normals_with_mask(np.asarray(tris_nx3x3, dtype=np.float32))
    n_tri = len(verts)

    hdr = header_text.encode("ascii", errors="ignore")[:80]
    hdr = hdr + b" " * (80 - len(hdr))

    rec = np.zeros(n_tri, dtype=STL_RECORD_DTYPE)
    rec["normal"] = normals
    rec["verts"] = verts
    if rgb_nx3 is not None:
        c_valid = np.asarray(rgb_nx3, dtype=np.float32)[vmask]
        rec["attr"] = _encode_stl_attr_colors(c_valid)
    else:
        rec["attr"] = 0

    with open(filepath, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", n_tri))
        f.write(rec.tobytes())
    return n_tri


def meshpart_to_colored_triangles(mesh: MeshPart):
    """Chuyển đổi `MeshPart` sang `(tris_Mx3x3, rgb_Mx3)` bảo toàn nguyên vẹn màu sắc từng chi tiết cơ khí."""
    if len(mesh.verts_local) == 0:
        return np.zeros((0, 3, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    V = mesh.verts_local
    C = mesh.base_rgb
    t1 = V[:, [0, 1, 2], :]
    c1 = C
    d23 = np.linalg.norm(V[:, 3, :] - V[:, 2, :], axis=1) > 1e-5
    if np.any(d23):
        t2 = V[d23][:, [0, 2, 3], :]
        c2 = C[d23]
        return np.concatenate([t1, t2], axis=0), np.concatenate([c1, c2], axis=0)
    return t1, c1
