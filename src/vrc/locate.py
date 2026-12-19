"""N4a: find the box on the table from one camera image (see specs/N4a.md and NOTES_N4a.md).

No assumption about the table's colour or texture. Method in short:
1. Coarse pass (half resolution, only the part of the image that can show the work area): the table's
   local colour is estimated by a large median filter; pixels whose colour the local table colour can't
   explain (allowing shadow-like darkening and some brightening) are foreground. Blobs of plausible size
   for the given box at that spot become candidates.
2. Each candidate is refined at full resolution: the table colours around it (a ring outside the blob) are
   clustered into a small palette; the box mask is what the palette (and mixes of two palette colours,
   for edges such as grid lines) can't explain. The box silhouette predicted from the known size (convex
   hull of the projected corners, optionally without the bottom edges of dark side faces) is fitted to
   the mask outline over (x, y, yaw) by robust Gauss-Newton, trying both assignments of the box's sides.
3. Verification: the fitted silhouette must match the mask (IoU, outline residual, inlier share), lie
   in the work area and be surrounded mostly by table-coloured pixels (rejects box-like arm parts).
   Anything doubtful returns None; a wrong pose is worse than no pose.
"""

from __future__ import annotations

import cv2
import numpy as np

K_MIN, K_MAX = 0.3, 1.25    # brightness factors still explained as table (shadow ... highlight)
THR = 0.07                  # foreground threshold, relative to the table's brightness (|rgb|)
THR_ABS = 10.0              # ... and never below this (grey levels; image noise is 2)
WORK_R = (0.09, 0.33)       # m, radial range from the base where a box is looked for (N3: 0.14-0.28)
WORK_ANG = np.deg2rad(72)   # rad, half-angle of the work area (N3: 60 deg)
MAX_REFINE = 6              # candidates refined per image, most plausible first

MIN_IOU = 0.80
MAX_RMS_PX = 2.5
MIN_INLIERS = 0.80
MIN_SURROUND = 0.5          # share of the silhouette's surroundings that must look like the table
SURROUND_DEG = 15.0         # colour angle within which a pixel counts as table (any brightness)

_DEBUG = None               # development aid: set to a list to collect refine details


def _planar(img):
    """(..., 3) image -> (3, N) float32 channel planes, and the squared norms (N,)."""
    c = np.ascontiguousarray(img.reshape(-1, 3).T, dtype=np.float32)
    return c, c[0] * c[0] + c[1] * c[1] + c[2] * c[2]


def _dot(c, A):
    return c[0] * A[0] + c[1] * A[1] + c[2] * A[2]


def _ray_d2(c, n2, A, kmin=K_MIN, d=None, a2=None):
    """Squared distance of colours c (3, N) to {k A : kmin <= k <= K_MAX}; A (3,) or (3, N)."""
    if a2 is None:
        a2 = _dot(A, A)
    if d is None:
        d = _dot(c, A)
    k = np.clip(d / np.maximum(a2, 1e-6), kmin, K_MAX)
    return n2 - 2 * k * d + k * k * a2


def _seg_d2(c, n2, A, B, kmin=K_MIN):
    """Squared distance of colours c to the mixes {a A + b B : a, b >= 0, kmin <= a + b <= K_MAX}
    (edges between two table colours, e.g. grid lines); outside the wedge, distance to the rays."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    G = np.array([[A @ A, A @ B], [A @ B, B @ B]])
    dA, dB = _dot(c, A.astype(np.float32)), _dot(c, B.astype(np.float32))
    rays = np.minimum(_ray_d2(c, n2, A, kmin, dA, float(G[0, 0])), _ray_d2(c, n2, B, kmin, dB, float(G[1, 1])))
    det = np.linalg.det(G)
    if det < 1e-6 * np.trace(G) ** 2:
        return rays
    Gi = np.linalg.inv(G)
    a = Gi[0, 0] * dA + Gi[0, 1] * dB
    b = Gi[1, 0] * dA + Gi[1, 1] * dB
    d_in = n2 - (a * dA + b * dB)          # residual of the least-squares projection
    s = a + b
    inside = (a >= 0) & (b >= 0) & (s >= kmin) & (s <= K_MAX)
    return np.where(inside, d_in, rays)


def _table_xy(K, T, u, v, z):
    """Intersection of the pixel rays with the plane at height z (base frame)."""
    d = T[:3, :3] @ (np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]).astype(np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - T[2, 3]) / d[2]
    ok = (t > 0) & np.isfinite(t)
    return T[0, 3] + t * d[0], T[1, 3] + t * d[1], ok


def _in_work(x, y, margin=0.0):
    r = np.hypot(x, y)
    return (WORK_R[0] - margin <= r) & (r <= WORK_R[1] + margin) & (np.abs(np.arctan2(y, x)) <= WORK_ANG + margin / 0.2)


def _box_corners(x, y, yaw, size, zt):
    w, l, h = size
    c, s = np.cos(yaw), np.sin(yaw)
    pts = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            px, py = sx * w, sy * l
            for z in (zt, zt + h):
                pts.append((x + c * px - s * py, y + s * px + c * py, z))
    return np.array(pts)


def _project(K, Tinv, P):
    Pc = Tinv[:3, :3] @ P.T + Tinv[:3, 3:4]
    uv = (K @ Pc)[:2] / Pc[2]
    return uv.T, Pc[2]


# silhouette models: which corners are part of the outline. Index = (ix * 2 + iy) * 2 + iz.
# "full" = the whole box; the others drop the bottom edges of side faces too dark to be told
# from the table (only the top face, or the top face plus one side face).
_TOP = [1, 3, 5, 7]
MODELS = {
    "full": list(range(8)),
    "top": _TOP,
    "+x": _TOP + [4, 6], "-x": _TOP + [0, 2], "+y": _TOP + [2, 6], "-y": _TOP + [0, 4],
}


def _hull(K, Tinv, pose, size, zt, model="full"):
    uv, depth = _project(K, Tinv, _box_corners(*pose, size, zt)[MODELS[model]])
    if np.any(depth <= 0):
        return None
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)


def _poly_dist(pts, poly):
    """Unsigned distance of points to the polygon outline."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    d = np.linalg.norm(ap - t[..., None] * ab[None], axis=-1)
    return d.min(1)


def _fit(K, Tinv, pts, pose0, size, zt, iters=15, model="full"):
    """Robust Gauss-Newton on outline distance over (x, y, yaw)."""
    pose = np.array(pose0, float)
    steps = np.array([2e-4, 2e-4, np.deg2rad(0.2)])

    def resid(p):
        hull = _hull(K, Tinv, p, size, zt, model)
        if hull is None:
            return None
        return _poly_dist(pts, hull)

    r = resid(pose)
    if r is None:
        return None, np.inf
    for _ in range(iters):
        sc = max(1.0, 1.4826 * np.median(r))
        wgt = np.where(r < 1.5 * sc, 1.0, 1.5 * sc / np.maximum(r, 1e-9))   # Huber
        J = np.empty((len(r), 3))
        for k in range(3):
            dp = np.zeros(3)
            dp[k] = steps[k]
            rk = resid(pose + dp)
            if rk is None:
                return None, np.inf
            J[:, k] = (rk - r) / steps[k]
        A = J.T @ (wgt[:, None] * J) + 1e-6 * np.eye(3)
        delta = -np.linalg.solve(A, J.T @ (wgt * r))
        delta[:2] = np.clip(delta[:2], -0.01, 0.01)
        delta[2] = np.clip(delta[2], -0.3, 0.3)
        # backtracking
        cost0 = np.sum(wgt * r ** 2)
        for a in (1.0, 0.5, 0.25, 0.1):
            rn = resid(pose + a * delta)
            if rn is not None and np.sum(wgt * rn ** 2) < cost0:
                pose, r = pose + a * delta, rn
                break
        else:
            break
        if np.all(np.abs(a * delta) < [2e-5, 2e-5, 1e-4]):
            break
    return pose, float(np.sqrt(np.mean(np.minimum(r, 5.0) ** 2)))


def _pose_matrix(x, y, yaw, z):
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    out[:3, 3] = [x, y, z]
    return out


def locate(image: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, table_height: float,
           object_size: np.ndarray) -> np.ndarray | None:
    image = np.asarray(image)
    K = np.asarray(K, np.float64)
    T = np.asarray(T_base_cam, np.float64)
    size = np.asarray(object_size, np.float64)
    zt = float(table_height)
    if image.ndim != 3 or image.shape[2] != 3 or not np.all(np.isfinite(T)) or np.any(size <= 0):
        return None
    H, W = image.shape[:2]
    Tinv = np.linalg.inv(T)

    # ---- image region that can show the work area (at table and box-top height), half resolution
    rr, aa = np.meshgrid(np.linspace(WORK_R[0], WORK_R[1], 6), np.linspace(-WORK_ANG, WORK_ANG, 13))
    P = np.concatenate([np.c_[rr.ravel() * np.cos(aa.ravel()), rr.ravel() * np.sin(aa.ravel()),
                              np.full(rr.size, z)] for z in (zt, zt + size[2])])
    uv, depth = _project(K, Tinv, P)
    if np.any(depth <= 0):
        uv = uv[depth > 0]
    pad = 40
    u0, v0 = np.clip(np.floor(uv.min(0)) - pad, 0, [W, H]).astype(int) // 2
    u1, v1 = np.clip(np.ceil(uv.max(0)) + pad, 0, [W, H]).astype(int) // 2
    if u1 - u0 < 16 or v1 - v0 < 16:
        return None
    sm = cv2.resize(image, (W // 2, H // 2), interpolation=cv2.INTER_AREA)[v0:v1, u0:u1]
    table_rgb = _table_colour(image, K, Tinv, zt)
    if table_rgb is None:
        return None

    # expected box size in pixels (largest, nearest case) -> median filter scale
    dmin = max(float(depth.min()), 0.05)
    box_px = K[0, 0] * (np.hypot(size[0], size[1]) + size[2]) / dmin       # full resolution
    q = cv2.resize(sm, ((u1 - u0) // 2, (v1 - v0) // 2), interpolation=cv2.INTER_AREA)
    ksz = int(np.clip(box_px / 4 * 2.5, 15, 99)) | 1
    bg = cv2.medianBlur(q, ksz)
    bg = cv2.resize(bg, (u1 - u0, v1 - v0), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    c, n2 = _planar(sm)
    b, b2 = _planar(bg)
    db = _dot(c, b)
    d2, d2c = _ray_d2(c, n2, b, K_MIN, db, b2), _ray_d2(c, n2, b, 0.0, db, b2)
    level = float(np.median(np.sqrt(b2[::17])))
    thr = max(THR * level, THR_ABS)
    # the median is wrong near corners of a patterned table (e.g. a checker): compare the pixels it
    # can't explain also with the background half a kernel away in four directions; keep the best
    sh = ksz  # half a kernel at quarter resolution = ksz px at half resolution
    hh, ww = bg.shape[:2]
    idx = np.flatnonzero(d2 > thr * thr)
    if len(idx):
        pb = np.ascontiguousarray(cv2.copyMakeBorder(bg, sh, sh, sh, sh, cv2.BORDER_REPLICATE).transpose(2, 0, 1))
        ys, xs = np.divmod(idx, ww)
        ci, ni = c[:, idx], n2[idx]
        for dy, dx in ((-sh, 0), (sh, 0), (0, -sh), (0, sh)):
            bs = pb[:, ys + sh + dy, xs + sh + dx]
            bs2 = bs[0] * bs[0] + bs[1] * bs[1] + bs[2] * bs[2]
            dbs = _dot(ci, bs)
            d2[idx] = np.minimum(d2[idx], _ray_d2(ci, ni, bs, K_MIN, dbs, bs2))
            d2c[idx] = np.minimum(d2c[idx], _ray_d2(ci, ni, bs, 0.0, dbs, bs2))
    res = np.sqrt(np.maximum(d2, 0)).reshape(sm.shape[:2])
    # colour-only residual: any darkening counts as shadow (separates a coloured box from its shadow)
    res_c = np.sqrt(np.maximum(d2c, 0)).reshape(sm.shape[:2])
    res = cv2.medianBlur(res.astype(np.float32), 3)
    res_c = cv2.medianBlur(res_c.astype(np.float32), 3)
    # two thresholds: the low one finds faint boxes, the high one separates a box from nearby clutter
    # (arm, its shadow, grid lines); thin structures (lines, edges) are removed by an opening
    cands = []
    for f, r_ in ((1.0, res), (2.0, res), (1.5, res_c)):
        fg = (r_ > f * thr).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(fg, connectivity=8)
        for i in range(1, n):
            x0, y0, bw, bh, area = stats[i]
            if area < 12:
                continue
            cu, cv_ = (cent[i] + [u0, v0]) * 2 + 0.5
            Xc, Yc, okc = _table_xy(K, T, np.array([cu]), np.array([cv_]), zt + size[2] / 2)
            if not okc[0] or not _in_work(Xc[0], Yc[0], 0.03):
                continue
            h_full = _hull(K, Tinv, (Xc[0], Yc[0], 0.0), size, zt)
            h_top = _hull(K, Tinv, (Xc[0], Yc[0], 0.0), size, zt, "top")
            if h_full is None:
                continue
            a_full = cv2.contourArea(h_full.astype(np.float32)) / 4
            a_top = cv2.contourArea(h_top.astype(np.float32)) / 4
            if not (0.4 * a_top <= area <= 4.0 * a_full):
                continue
            blob = (2 * (x0 + u0), 2 * (y0 + v0), 2 * bw, 2 * bh)
            if any(np.hypot(cu - o[3][0], cv_ - o[3][1]) < 0.3 * o[2] for o in cands):
                continue                                    # same blob at both thresholds
            cands.append((abs(np.log(area / (0.5 * (a_top + a_full)))), blob, np.sqrt(a_full * 4), (cu, cv_)))
    cands.sort(key=lambda t: t[0])

    best = None
    for _, blob, px, _ in cands[:MAX_REFINE]:
        cand = _refine(image, K, T, Tinv, size, zt, blob, px, thr, (res, u0, v0), table_rgb)
        if cand is not None and (best is None or cand[1] > best[1]):
            best = cand
        if best is not None and best[1] > 0.9 and best[2] < 1.0:
            break                                   # a clean, unambiguous fit
    if best is None:
        return None
    x, y, yaw = best[0]
    if not _in_work(x, y):
        return None
    return _pose_matrix(x, y, yaw, zt + size[2] / 2)


def _table_colour(image, K, Tinv, zt):
    """Median colour of the work area on the table plane (the table covers most of it)."""
    r, a = np.meshgrid(np.linspace(WORK_R[0], WORK_R[1], 12), np.linspace(-WORK_ANG, WORK_ANG, 25))
    P = np.c_[r.ravel() * np.cos(a.ravel()), r.ravel() * np.sin(a.ravel()), np.full(r.size, zt)]
    uv, depth = _project(K, Tinv, P)
    H, W = image.shape[:2]
    ok = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
    if ok.sum() < 30:
        return None
    uv = np.round(uv[ok]).astype(int)
    return np.median(image[uv[:, 1], uv[:, 0]].astype(np.float64), axis=0)


def _surround_table_share(image, hull, table_rgb):
    """Share of pixels just outside the silhouette whose colour is the table's (any brightness)."""
    H, W = image.shape[:2]
    cen = hull.mean(0)
    pts = []
    for a, b in zip(hull, np.roll(hull, -1, axis=0)):
        k = max(2, int(np.linalg.norm(b - a) / 2))
        pts.append(a + (b - a) * (np.arange(k) / k)[:, None])
    pts = np.concatenate(pts)
    dirs = pts - cen
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
    ring = np.concatenate([pts + o * dirs for o in (4.0, 7.0)])
    ring = np.round(ring).astype(int)
    ok = (ring[:, 0] >= 0) & (ring[:, 0] < W) & (ring[:, 1] >= 0) & (ring[:, 1] < H)
    if ok.mean() < 0.8:
        return 0.0
    col = image[ring[ok, 1], ring[ok, 0]].astype(np.float64)
    t = table_rgb / max(np.linalg.norm(table_rgb), 1e-9)
    nc = np.linalg.norm(col, axis=1)
    cosang = (col @ t) / np.maximum(nc, 1e-9)
    table = (cosang >= np.cos(np.deg2rad(SURROUND_DEG))) | (nc < 0.2 * np.linalg.norm(table_rgb))
    return float(table.mean())


def _palette(colours, k_max=3):
    """A few representative table colours from the ring around a candidate."""
    data = colours.astype(np.float32)
    if len(data) > 3000:
        data = data[np.linspace(0, len(data) - 1, 3000).astype(int)]
    k = min(k_max, len(data))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    cv2.setRNGSeed(1)
    _, lab, centres = cv2.kmeans(data, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab.ravel(), minlength=k)
    return centres[counts >= 0.04 * len(data)]


def _refine(image, K, T, Tinv, size, zt, blob, px, thr, coarse, table_rgb):
    H, W = image.shape[:2]
    x0, y0, bw, bh = blob
    m = int(12 + px)
    xa, ya = max(0, x0 - m), max(0, y0 - m)
    xb, yb = min(W, x0 + bw + m), min(H, y0 + bh + m)
    roi = image[ya:yb, xa:xb]
    rh, rw = roi.shape[:2]
    # ring: ROI pixels well outside the coarse blob
    inner = np.zeros((rh, rw), np.uint8)
    inner[y0 - ya:y0 - ya + bh, x0 - xa:x0 - xa + bw] = 1
    inner = cv2.dilate(inner, np.ones((3, 3), np.uint8), iterations=int(6 + px / 3))
    # ... and explained by the local table colour of the coarse pass (not the arm, lines or other clutter)
    cres, u0, v0 = coarse
    yy = np.clip(np.arange(ya, yb) // 2 - v0, 0, cres.shape[0] - 1)
    xx = np.clip(np.arange(xa, xb) // 2 - u0, 0, cres.shape[1] - 1)
    table_like = cres[np.ix_(yy, xx)] < thr
    ring = roi[(inner == 0) & table_like]
    if len(ring) < 200:
        return None
    pal = _palette(ring)
    if np.any(np.sum(pal >= 250, axis=1) >= 2):
        return None     # over-exposed (clipped) table: its colour, and so its shadows, can't be modelled
    c, n2 = _planar(roi)
    # two masks: (a) shadow-tolerant down to K_MIN (dark box faces count as box), (b) colour only, any
    # darkness explained as shadow (for hard, dark shadows next to the box). The better fit wins.
    best = None
    for kmin in (K_MIN, 0.0):
        r = _fit_mask(image, K, T, Tinv, size, zt, blob, (xa, ya), c, n2, pal, kmin, thr, (rh, rw), table_rgb)
        if r is not None and (best is None or r[2] < best[2]):
            best = r
        if best is not None and best[2] < 1.0:
            break                                   # a clean fit: no need for the other mask
    return best


def _fit_mask(image, K, T, Tinv, size, zt, blob, org, c, n2, pal, kmin, thr, shape, table_rgb):
    x0, y0, bw, bh = blob
    xa, ya = org
    rh, rw = shape
    d2 = np.full(c.shape[1], np.inf, np.float32)
    for i in range(len(pal)):
        d2 = np.minimum(d2, _ray_d2(c, n2, pal[i], kmin))
        for j in range(i + 1, len(pal)):
            d2 = np.minimum(d2, _seg_d2(c, n2, pal[i], pal[j], kmin))
    res = np.sqrt(np.maximum(d2, 0)).reshape(rh, rw)
    res = cv2.GaussianBlur(res, (3, 3), 0)
    fg = (res > thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n < 2:
        return None
    # the component that covers most of the coarse blob's box
    sub = lab[y0 - ya:y0 - ya + bh, x0 - xa:x0 - xa + bw]
    cnt_in = np.bincount(sub.ravel(), minlength=n)
    cnt_in[0] = 0
    k = int(np.argmax(cnt_in))
    if cnt_in[k] == 0:
        return None
    blobm = (lab == k).astype(np.uint8)
    # the silhouette of a box is convex: use the blob's convex hull (fills notches where an edge or
    # a low-contrast face meets the table colours), sampled densely along its edges
    cnts, _ = cv2.findContours(blobm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hv = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64)
    filled = np.zeros_like(blobm)
    cv2.fillConvexPoly(filled, hv.astype(np.int32), 1)
    # the outline must not touch the ROI / image border (box partly out of view, or a large region)
    if np.any(hv[:, 0] <= 0) or np.any(hv[:, 1] <= 0) or np.any(hv[:, 0] >= rw - 1) or np.any(hv[:, 1] >= rh - 1):
        return None
    cen = hv.mean(0)
    seg = []
    for a, b in zip(hv, np.roll(hv, -1, axis=0)):
        kk = max(1, int(np.ceil(np.linalg.norm(b - a))))
        seg.append(a + (b - a) * (np.arange(kk) / kk)[:, None])
    pts = np.concatenate(seg)
    # pixel centres on the outline lie half a pixel inside the true edge
    dirs = pts - cen
    pts = pts + 0.5 * dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9) + [xa, ya]
    if len(pts) > 160:
        pts = pts[np.linspace(0, len(pts) - 1, 160).astype(int)]

    # initial guesses: minimum-area rectangle of the outline on the mid-height plane (whole box seen)
    # and on the top plane (only the top face seen; side faces as dark as the table's shadows)
    best = None
    for model, zp in (("full", zt + size[2] / 2), ("top", zt + size[2])):
        Xm, Ym, okm = _table_xy(K, T, pts[:, 0], pts[:, 1], zp)
        if not np.all(okm):
            return None
        (cx, cy), _, ang = cv2.minAreaRect(np.c_[Xm, Ym].astype(np.float32) * 1000)
        for yaw0 in (np.deg2rad(ang), np.deg2rad(ang) + np.pi / 2):
            pose, rms = _fit(K, Tinv, pts, (cx / 1000, cy / 1000, yaw0), size, zt, model=model)
            if pose is not None and (best is None or rms < best[1]):
                best = (pose, rms, model)
        if best is not None and best[1] < 0.8:
            break
    if best is None:
        return None
    for model in MODELS:
        if model in ("full", "top") or best[1] < 0.8:
            continue
        pose, rms = _fit(K, Tinv, pts, best[0], size, zt, iters=8, model=model)
        if pose is not None and rms < best[1] - 0.05:
            best = (pose, rms, model)
    pose, rms, model = best

    # verification
    hull = _hull(K, Tinv, pose, size, zt, model)
    if hull is None:
        return None
    pred = np.zeros_like(blobm)
    cv2.fillConvexPoly(pred, np.round((hull - [xa, ya]) * 16).astype(np.int32), 1, shift=4)
    iou = np.logical_and(pred, filled).sum() / max(np.logical_or(pred, filled).sum(), 1)
    inl = np.mean(_poly_dist(pts, hull) < 2.5)
    if _DEBUG is not None:
        _DEBUG.append(dict(roi=(xa, ya), filled=filled, fg=fg, pts=pts, hull=hull, iou=iou, rms=rms, inl=inl,
                           model=model, pal=pal))
    if iou < MIN_IOU or rms > MAX_RMS_PX or inl < MIN_INLIERS:
        return None
    # a box stands on the table: most of its surroundings must look like the table (or its shadow).
    # Rejects box-like parts of the arm, e.g. the dark window of the wrist-camera mount.
    if _surround_table_share(image, hull, table_rgb) < MIN_SURROUND:
        return None
    return pose, iou, rms
