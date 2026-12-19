"""N4a reference locator (evaluator-owned): simple, colour-agnostic, no learning.

1. Region of interest: the table area in front of the robot (base-frame z = table_height, x > 0,
   0.10 m < r < 0.40 m), projected into the image with K and T_base_cam.
2. Table model: median chromaticity (r, g) = (R, G) / (R + G + B) and median brightness in that region.
   Foreground = chromaticity differs from the table's by > CHROMA_TOL, or brightness > 1.35 x the table's.
   (Shadows keep the table's chromaticity under white light, so they are not foreground.)
3. Connected blobs (after a 3 x 3 opening). For each blob: back-project the convex hull of its outline onto
   the plane of the box top (z = table + size z) and the table plane (z = table). For a box on the table seen
   by one pinhole camera, the overlap of the two is the box footprint (sides seen at an angle fall outside one
   of them). Minimum-area rectangle of the overlap -> centre and yaw.
4. Accept the blob whose rectangle matches the known box size best (each side within SIZE_TOL, overlap filling
   at least MIN_FILL of the rectangle); else None.
"""
from __future__ import annotations

import cv2
import numpy as np

CHROMA_TOL = 0.03
BRIGHT_RATIO = 1.35
MIN_BLOB_PX = 15
SIZE_TOL = 0.15           # relative, per side
MIN_FILL = 0.85           # overlap area / rectangle area
ROI_R = (0.10, 0.40)      # box corners are >= 0.115 m from the base axis (N3: r >= 0.14 m, half-diagonal <= 25 mm)


def _backproject(uv: np.ndarray, Kinv: np.ndarray, T: np.ndarray, z0: float) -> np.ndarray:
    d = (T[:3, :3] @ (Kinv @ np.c_[uv, np.ones(len(uv))].T)).T
    c = T[:3, 3]
    s = (z0 - c[2]) / d[:, 2]
    return c[:2] + s[:, None] * d[:, :2]


def _roi_mask(shape, K, T, z0) -> np.ndarray:
    a = np.linspace(-np.pi / 2, np.pi / 2, 61)
    pts = np.r_[np.c_[ROI_R[1] * np.cos(a), ROI_R[1] * np.sin(a)], np.c_[ROI_R[0] * np.cos(a[::-1]), ROI_R[0] * np.sin(a[::-1])]]
    Tinv = np.linalg.inv(T)
    pc = (Tinv[:3, :3] @ np.c_[pts, np.full(len(pts), z0)].T).T + Tinv[:3, 3]
    pc = pc[pc[:, 2] > 0.05]
    uv = (K @ (pc / pc[:, 2:3]).T).T[:, :2]
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
    return m.astype(bool)


def locate(image, K, T_base_cam, table_height, object_size):
    K = np.asarray(K, float)
    T = np.asarray(T_base_cam, float)
    size = np.asarray(object_size, float)
    roi = _roi_mask(image.shape, K, T, table_height)
    if roi.sum() < 1000:
        return None
    img = cv2.GaussianBlur(image, (5, 5), 0).astype(np.float32)
    s = img.sum(axis=2) + 1e-3
    r, g = img[:, :, 0] / s, img[:, :, 1] / s
    r0, g0, s0 = np.median(r[roi]), np.median(g[roi]), np.median(s[roi])
    fg = ((np.hypot(r - r0, g - g0) > CHROMA_TOL) | (s > BRIGHT_RATIO * s0)) & roi
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    Kinv = np.linalg.inv(K)
    want = np.sort(size[:2])
    best, best_score = None, np.inf
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_BLOB_PX:
            continue
        x, y, w, h = stats[i, :4]
        sub = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.convexHull(np.vstack(cnts)).reshape(-1, 2).astype(float) + [x, y]
        if len(hull) < 3:
            continue
        top = _backproject(hull, Kinv, T, table_height + size[2])
        bot = _backproject(hull, Kinv, T, table_height)
        top_h = cv2.convexHull((top * 1e3).astype(np.float32))
        bot_h = cv2.convexHull((bot * 1e3).astype(np.float32))
        area, inter = cv2.intersectConvexConvex(top_h, bot_h)
        if inter is None or area <= 0 or len(inter) < 3:
            continue
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(inter.reshape(-1, 2))
        dims = np.array([rw, rh]) * 1e-3
        rel = np.abs(np.sort(dims) - want) / want
        if np.any(rel > SIZE_TOL) or area / max(rw * rh, 1e-9) < MIN_FILL:
            continue
        score = float(rel.sum())
        if score < best_score:
            th = np.radians(ang)
            u_w = np.array([np.cos(th), np.sin(th)])        # direction of the rw side
            # box x (size[0]) along the rectangle side that matches it better
            if abs(dims[0] - size[0]) + abs(dims[1] - size[1]) <= abs(dims[0] - size[1]) + abs(dims[1] - size[0]):
                ux = u_w
            else:
                ux = np.array([-u_w[1], u_w[0]])
            yaw = float(np.arctan2(ux[1], ux[0]))
            best_score, best = score, (cx * 1e-3, cy * 1e-3, yaw)
    if best is None:
        return None
    cx, cy, yaw = best
    c, s_ = np.cos(yaw), np.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = [[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]
    out[:3, 3] = [cx, cy, table_height + size[2] / 2.0]
    return out
