"""N2 reference solver (evaluator-owned): OpenCV ChArUco detection + solvePnP + cv2.calibrateHandEye.

Eye-to-hand inversion: cv2.calibrateHandEye solves the eye-in-hand problem
(gripper2base, target2cam) -> cam2gripper. For a fixed camera and a board on the gripper we pass
base2gripper (= inverse of T_base_gripper) in place of gripper2base; the output is then
cam2base = T_base_cam.

Entry points (same interface as vrc.handeye.calibrate):
  calibrate_tsai, calibrate_park : one method each.
  calibrate                      : runs both, keeps the one with the lower ground-truth-free
                                   consistency residual (see _consistency_mm).

How the gate picks "the better of the two" for the cross-check: the harness runs Tsai and Park
on the same trials and uses the method with the lower median translation error against the
true camera pose. That choice uses ground truth, per run; it is made by the evaluator, never
inside a solver, and it can only make the cross-check stricter.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_CORNERS = 8          # skip images with fewer detected ChArUco corners
MAX_REPROJ_PX = 2.0      # skip images whose PnP RMS reprojection error is larger


def _board(board: dict):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, board["dictionary"]))
    b = cv2.aruco.CharucoBoard((board["squares_x"], board["squares_y"]),
                               board["square_length_m"], board["marker_length_m"], d)
    b.setLegacyPattern(bool(board.get("legacy_pattern", False)))
    return b


def board_poses(images, K, board) -> list:
    """Per image: T_cam_board (4x4) or None if the board is not detected well."""
    b = _board(board)
    det = cv2.aruco.CharucoDetector(b)
    out = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        cc, ci, _, _ = det.detectBoard(gray)
        if ci is None or len(ci) < MIN_CORNERS:
            out.append(None)
            continue
        obj, imgp = b.matchImagePoints(cc, ci)
        ok, rv, tv = cv2.solvePnP(obj, imgp, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            out.append(None)
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, axis=1))))
        if rms > MAX_REPROJ_PX:
            out.append(None)
            continue
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rv)[0]
        T[:3, 3] = tv.ravel()
        out.append(T)
    return out


def _inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def _solve(poses, T_base_gripper, method) -> np.ndarray:
    pairs = [(Tg, Tc) for Tg, Tc in zip(T_base_gripper, poses) if Tc is not None]
    if len(pairs) < 3:
        raise RuntimeError(f"only {len(pairs)} usable images")
    T_g_b = [_inv(np.asarray(Tg, float)) for Tg, _ in pairs]  # base2gripper (eye-to-hand inversion)
    R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_g_b], [T[:3, 3] for T in T_g_b],
                                [Tc[:3, :3] for _, Tc in pairs], [Tc[:3, 3] for _, Tc in pairs],
                                method=method)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T


def _consistency_mm(T_base_cam, poses, T_base_gripper) -> float:
    """Ground-truth-free residual: spread of the implied board-on-gripper position across images."""
    pts = []
    for Tg, Tc in zip(T_base_gripper, poses):
        if Tc is not None:
            pts.append((_inv(np.asarray(Tg, float)) @ T_base_cam @ Tc)[:3, 3])
    pts = np.array(pts)
    return float(1e3 * np.sqrt(np.mean(np.sum((pts - pts.mean(0)) ** 2, axis=1))))


def calibrate_tsai(images, T_base_gripper, K, board):
    return _solve(board_poses(images, K, board), T_base_gripper, cv2.CALIB_HAND_EYE_TSAI)


def calibrate_park(images, T_base_gripper, K, board):
    return _solve(board_poses(images, K, board), T_base_gripper, cv2.CALIB_HAND_EYE_PARK)


def calibrate(images, T_base_gripper, K, board):
    poses = board_poses(images, K, board)
    cands = [_solve(poses, T_base_gripper, m) for m in (cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_PARK)]
    return min(cands, key=lambda T: _consistency_mm(T, poses, T_base_gripper))
