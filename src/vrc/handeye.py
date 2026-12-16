"""Eye-to-hand calibration (own solver): camera fixed in the world, ChArUco board on the gripper.

Unknowns
    X = T_base_cam       (camera in the robot base frame)       <- returned
    Y = T_gripper_board  (board on the gripper; nuisance)
Model for image i, with G_i = T_base_gripper[i] and C_i = T_cam_board (seen in image i):
    G_i @ Y = X @ C_i

Pipeline
    1. OpenCV detects the ChArUco corners and estimates the per-image board pose C_i
       (cv2.aruco + solvePnP only; no OpenCV hand-eye routine is used).
    2. Closed-form start (Park & Martin on relative motions): from G_i Y = X C_i,
       A_ij X = X B_ij with A_ij = G_j G_i^-1, B_ij = C_j C_i^-1. The rotation comes from the
       log-map axis vectors (alpha = R_X beta, solved with SVD/Kabsch), the translation from
       the stacked linear system (R_A - I) t_X = R_X t_B - t_A. Y is then the average of G_i^-1 X C_i.
    3. Joint refinement of X and Y (12 parameters) by Levenberg-Marquardt on the reprojection
       error of all detected corners, with a Huber weight, followed by one pass that drops
       images whose reprojection error is far above the rest.
All steps are deterministic (no random sampling).
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_CORNERS = 8          # ChArUco corners needed for a usable view
MAX_PNP_RMS_PX = 3.0     # per-image PnP reprojection RMS limit
MIN_VIEWS = 3            # hand-eye needs at least two relative motions with different axes
HUBER_PX = 2.0           # Huber threshold on the per-corner reprojection error


# --------------------------------------------------------------------------- small SE(3) helpers
def _skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + _skew(w)
    k = w / th
    Kx = _skew(k)
    return np.eye(3) + np.sin(th) * Kx + (1.0 - np.cos(th)) * Kx @ Kx


def _log_so3(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return 0.5 * v
    if np.pi - th < 1e-6:  # near pi: axis from the symmetric part
        M = (R + np.eye(3)) / 2.0
        k = np.sqrt(np.clip(np.diag(M), 0.0, None))
        i = int(np.argmax(k))
        k = M[:, i] / k[i]
        k /= np.linalg.norm(k)
        if np.dot(k, v) < 0:
            k = -k
        return th * k
    return th / (2.0 * np.sin(th)) * v


def _project_to_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def _inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def _make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# --------------------------------------------------------------------------- board handling
def _get(board, names, default=None):
    for n in names:
        if n in board:
            return board[n]
    if default is not None:
        return default
    raise ValueError(f"board dict: none of the keys {names} found (keys: {sorted(board)})")


def _make_board(board: dict):
    d = _get(board, ("dictionary", "dict", "aruco_dict", "dictionary_name"))
    if isinstance(d, str):
        name = d if d.startswith("DICT_") else "DICT_" + d
        d = getattr(cv2.aruco, name.upper())
    dictionary = cv2.aruco.getPredefinedDictionary(int(d))
    if "squares" in board:
        sx, sy = board["squares"]
    else:
        sx = _get(board, ("squares_x", "squaresX", "nx", "cols"))
        sy = _get(board, ("squares_y", "squaresY", "ny", "rows"))
    sq = float(_get(board, ("square_length", "square_length_m", "square_size", "square_size_m", "square")))
    mk = float(_get(board, ("marker_length", "marker_length_m", "marker_size", "marker_size_m", "marker")))
    cb = cv2.aruco.CharucoBoard((int(sx), int(sy)), sq, mk, dictionary)
    legacy = board.get("legacy", board.get("legacy_pattern", None))
    if legacy is not None:
        cb.setLegacyPattern(bool(legacy))
    return cb


def _detect(img, detector, obj_all):
    """Return (object points Nx3, image points Nx2) or None if the view is not usable."""
    if img is None:
        return None
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] >= 3:
        gray = cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    elif img.ndim == 2:
        gray = img.astype(np.uint8)
    else:
        return None
    try:
        corners, ids, _, _ = detector.detectBoard(gray)
    except cv2.error:
        return None
    if ids is None or corners is None or len(ids) < MIN_CORNERS:
        return None
    ids = ids.reshape(-1)
    obj = obj_all[ids].astype(np.float64)
    pts = corners.reshape(-1, 2).astype(np.float64)
    # Corners must span the board in two directions (no single row/column).
    if np.ptp(obj[:, 0]) < 1e-9 or np.ptp(obj[:, 1]) < 1e-9:
        return None
    return obj, pts


def _board_pose(obj, pts, K):
    """Per-image board pose C = T_cam_board via solvePnP; None if it does not fit well."""
    dist = np.zeros(5)
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, pts, K, dist, rvec, tvec)
    except cv2.error:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts) ** 2, axis=1))))
    if not np.isfinite(rms) or rms > MAX_PNP_RMS_PX or tvec[2, 0] <= 0:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return _make_T(R, tvec.reshape(3))


# --------------------------------------------------------------------------- closed form
def _park_martin(G, C):
    """Solve A X = X B over all pairs (A = G_j G_i^-1, B = C_j C_i^-1)."""
    n = len(G)
    Ginv = [_inv(g) for g in G]
    Cinv = [_inv(c) for c in C]
    alphas, betas, As, Bs = [], [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            A = G[j] @ Ginv[i]
            B = C[j] @ Cinv[i]
            a, b = _log_so3(A[:3, :3]), _log_so3(B[:3, :3])
            if np.linalg.norm(a) < np.deg2rad(2.0):  # too small to carry axis information
                continue
            alphas.append(a)
            betas.append(b)
            As.append(A)
            Bs.append(B)
    if len(alphas) < 2:
        raise ValueError("hand-eye: not enough rotation between the usable views")
    M = sum(np.outer(a, b) for a, b in zip(alphas, betas))   # alpha = R beta
    U, S, Vt = np.linalg.svd(M)
    if S[1] < 1e-9 * max(S[0], 1e-12):
        raise ValueError("hand-eye: all motions rotate about one axis; X is not observable")
    RX = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    Am = np.vstack([A[:3, :3] - np.eye(3) for A in As])
    bm = np.concatenate([RX @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    tX, *_ = np.linalg.lstsq(Am, bm, rcond=None)
    X = _make_T(RX, tX)
    # Y = G_i^-1 X C_i, averaged.
    Ys = [Ginv[i] @ X @ C[i] for i in range(n)]
    RY = _project_to_so3(sum(y[:3, :3] for y in Ys))
    tY = np.mean([y[:3, 3] for y in Ys], axis=0)
    return X, _make_T(RY, tY)


# --------------------------------------------------------------------------- refinement
class _Problem:
    def __init__(self, G, obs, K):
        self.G = G
        self.obs = obs            # list of (obj Nx3, pts Nx2)
        self.K = K

    @staticmethod
    def apply(X0, Y0, p):
        X = _make_T(_exp_so3(p[0:3]) @ X0[:3, :3], X0[:3, 3] + p[3:6])
        Y = _make_T(_exp_so3(p[6:9]) @ Y0[:3, :3], Y0[:3, 3] + p[9:12])
        return X, Y

    def residuals(self, X, Y, idx=None):
        Xi = _inv(X)
        K = self.K
        out = []
        for i in (range(len(self.G)) if idx is None else idx):
            obj, pts = self.obs[i]
            T = Xi @ self.G[i] @ Y                       # T_cam_board predicted
            P = obj @ T[:3, :3].T + T[:3, 3]
            z = P[:, 2:3]
            z = np.where(np.abs(z) < 1e-9, 1e-9, z)
            uv = (P[:, :2] / z) @ K[:2, :2].T + K[:2, 2]
            out.append((uv - pts).reshape(-1))
        return out

    def per_view_rms(self, X, Y, idx):
        return np.array([np.sqrt(np.mean(r ** 2) * 2.0) for r in self.residuals(X, Y, idx)])


def _huber_w(r, delta):
    # per-corner weights from the 2D error norm
    e = np.sqrt(r[0::2] ** 2 + r[1::2] ** 2)
    w = np.where(e <= delta, 1.0, delta / np.maximum(e, 1e-12))
    return np.repeat(w, 2)


def _refine(prob, X0, Y0, idx, iters=60):
    def stacked(p):
        X, Y = _Problem.apply(X0, Y0, p)
        return np.concatenate(prob.residuals(X, Y, idx))

    p = np.zeros(12)
    lam = 1e-3
    r = stacked(p)
    w = _huber_w(r, HUBER_PX)
    cost = float(np.sum(w * r * r))
    h = np.array([1e-6] * 3 + [1e-6] * 3 + [1e-6] * 3 + [1e-6] * 3)
    for _ in range(iters):
        J = np.empty((r.size, 12))
        for k in range(12):
            d = np.zeros(12)
            d[k] = h[k]
            J[:, k] = (stacked(p + d) - stacked(p - d)) / (2.0 * h[k])
        Jw = J * w[:, None]
        H = J.T @ Jw
        g = Jw.T @ r
        improved = False
        for _ in range(10):
            step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            p_new = p + step
            r_new = stacked(p_new)
            w_new = _huber_w(r_new, HUBER_PX)
            c_new = float(np.sum(w_new * r_new * r_new))
            if c_new < cost:
                improved = True
                rel = (cost - c_new) / max(cost, 1e-300)
                p, r, w, cost = p_new, r_new, w_new, c_new
                lam = max(lam / 10.0, 1e-12)
                break
            lam *= 10.0
        if not improved or rel < 1e-12 or np.max(np.abs(step)) < 1e-12:
            break
    return _Problem.apply(X0, Y0, p)


# --------------------------------------------------------------------------- public API
def calibrate(images: list[np.ndarray],
              T_base_gripper: list[np.ndarray],
              K: np.ndarray,
              board: dict) -> np.ndarray:
    """Eye-to-hand calibration. Returns T_base_cam (4x4, metres).

    Images where the board is not found well are skipped. Raises ValueError if fewer than
    MIN_VIEWS usable views remain or the motions do not make the camera pose observable.
    """
    if len(images) != len(T_base_gripper):
        raise ValueError("calibrate: images and T_base_gripper must have the same length")
    K = np.asarray(K, dtype=np.float64)
    cb = _make_board(board)
    detector = cv2.aruco.CharucoDetector(cb)
    obj_all = np.asarray(cb.getChessboardCorners(), dtype=np.float64)

    G, C, obs = [], [], []
    for img, Tg in zip(images, T_base_gripper):
        Tg = np.asarray(Tg, dtype=np.float64)
        if Tg.shape != (4, 4) or not np.all(np.isfinite(Tg)):
            continue
        det = _detect(img, detector, obj_all)
        if det is None:
            continue
        Tc = _board_pose(det[0], det[1], K)
        if Tc is None:
            continue
        Tg = Tg.copy()
        Tg[:3, :3] = _project_to_so3(Tg[:3, :3])
        G.append(Tg)
        C.append(Tc)
        obs.append(det)
    if len(G) < MIN_VIEWS:
        raise ValueError(f"hand-eye: only {len(G)} usable views (need >= {MIN_VIEWS})")

    X, Y = _park_martin(G, C)
    prob = _Problem(G, obs, K)
    idx = list(range(len(G)))
    X, Y = _refine(prob, X, Y, idx)

    # One outlier pass: drop views that fit far worse than the rest, then refine again.
    rms = prob.per_view_rms(X, Y, idx)
    limit = max(3.0 * float(np.median(rms)), 1.0)
    keep = [i for i, e in zip(idx, rms) if e <= limit]
    if MIN_VIEWS <= len(keep) < len(idx):
        X, Y = _refine(prob, X, Y, keep)

    X[:3, :3] = _project_to_so3(X[:3, :3])
    X[3] = [0.0, 0.0, 0.0, 1.0]
    return X
