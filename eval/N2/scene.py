"""N2 evaluation scene: SO-101 + fixed world camera + ChArUco board on the gripper.

Owner: evaluator. Builders must not import this module from src/.

Frames (all 4x4, metres):
  base     : the robot's `base` body (checked at load time; identity in the vendored model).
  gripper  : the site `gripperframe` (the N1 end-effector frame).
  cam      : OpenCV camera frame (x right, y down, z forward). MuJoCo cameras look along
             -z with y up, so R_world_cvcam = R_world_mjcam @ diag(1, -1, -1).
  board    : OpenCV ChArUco object frame: origin at the outer corner of the square grid,
             x along the 7 squares, y along the 5 squares, z = x cross y (points away from
             the printed face). Charuco corner k is at ((k % 6 + 1) * 30 mm, (k // 6 + 1) * 30 mm, 0).

The scene is built programmatically from sim/models/so101/scene.xml with mujoco.MjSpec;
nothing in sim/models/ is modified. Truth (T_base_cam, T_gripper_board, joint angles) stays
in the Trial object; the solver only receives images, T_base_gripper, K and the board dict.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCENE_XML = REPO / "sim/models/so101/scene.xml"
SITE = "gripperframe"
BASE_BODY = "base"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

WIDTH, HEIGHT = 1280, 960
FOVY_RANGE_DEG = (45.0, 60.0)

# ChArUco board (specs/N2.md)
SQUARES_X, SQUARES_Y = 7, 5
SQUARE_M, MARKER_M = 0.030, 0.022
DICT_NAME = "DICT_5X5_100"
BOARD_MARGIN_M = 0.010          # white border around the grid
TEX_PX_PER_M = 8000             # 8 px per mm -> 240 px per square
BACKING_THICK_M = 0.004
GRID_W, GRID_H = SQUARES_X * SQUARE_M, SQUARES_Y * SQUARE_M

BOARD = {
    "dictionary": DICT_NAME,
    "squares_x": SQUARES_X,
    "squares_y": SQUARES_Y,
    "square_length_m": SQUARE_M,
    "marker_length_m": MARKER_M,
    "legacy_pattern": False,
    "frame": "OpenCV CharucoBoard object frame (as returned by board.getChessboardCorners())",
}

# Pose-selection rules
MIN_PAIR_ROT_DEG = 30.0         # main set: every pair of gripper orientations >= 30 deg apart
LOW_VARIETY_HALF_DEG = 5.0      # low-variety stress set: all within 5 deg of a centre (pairwise <= 10 deg)
MAX_VIEW_TILT_DEG = 50.0        # board normal vs. direction to camera
IMG_MARGIN_PX = 15.0
MIN_BOARD_Z_M = 0.02            # every board corner above the table
JOINT_MARGIN = 0.02             # fraction of the range kept away from each limit


def _cv_board():
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT_NAME))
    return cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), SQUARE_M, MARKER_M, d)


@lru_cache(maxsize=1)
def board_texture() -> np.ndarray:
    """RGB texture of the board incl. white margin; row 0 = board y = -margin."""
    gw, gh = round(GRID_W * TEX_PX_PER_M), round(GRID_H * TEX_PX_PER_M)
    grid = _cv_board().generateImage((gw, gh), marginSize=0, borderBits=1)
    m = round(BOARD_MARGIN_M * TEX_PX_PER_M)
    full = cv2.copyMakeBorder(grid, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    return np.ascontiguousarray(np.repeat(full[:, :, None], 3, axis=2))


def board_corners_obj() -> np.ndarray:
    return _cv_board().getChessboardCorners().astype(float)  # (24, 3)


def board_outline_obj(margin: float = 0.0) -> np.ndarray:
    m = margin
    return np.array([[-m, -m, 0], [GRID_W + m, -m, 0], [GRID_W + m, GRID_H + m, 0], [-m, GRID_H + m, 0]], float)


# ---------------------------------------------------------------- small SE(3) helpers
def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def axis_angle(axis: np.ndarray, ang: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx


def mat2quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(-1))
    return q


def random_rotation_small(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    v = rng.normal(size=3)
    return axis_angle(v, np.radians(rng.uniform(0, max_deg)))


def K_from_fovy(fovy_deg: float) -> np.ndarray:
    """Pinhole K for a MuJoCo camera, OpenCV pixel convention (pixel centres at integers)."""
    f = (HEIGHT / 2.0) / np.tan(np.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, (WIDTH - 1) / 2.0], [0.0, f, (HEIGHT - 1) / 2.0], [0.0, 0.0, 1.0]])


MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


# ---------------------------------------------------------------- model
class Scene:
    """One compiled model; the camera pose, fovy and board mount are set per trial."""

    def __init__(self):
        spec = mujoco.MjSpec.from_file(str(SCENE_XML))
        spec.visual.global_.offwidth = WIDTH
        spec.visual.global_.offheight = HEIGHT

        tex = board_texture()
        t = spec.add_texture()
        t.name = "charuco_tex"
        t.type = mujoco.mjtTexture.mjTEXTURE_2D
        t.width, t.height, t.nchannel = tex.shape[1], tex.shape[0], 3
        t.data = tex.tobytes()
        mat = spec.add_material()
        mat.name = "charuco_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "charuco_tex"
        mat.specular, mat.shininess, mat.reflectance = 0.0, 0.0, 0.0
        mat.emission = 0.25

        m = BOARD_MARGIN_M
        x0, x1, y0, y1 = -m, GRID_W + m, -m, GRID_H + m
        mesh = spec.add_mesh()
        mesh.name = "charuco_quad"
        # front face is seen from the board's -z side (where the camera is)
        mesh.uservert = [x0, y0, 0, x1, y0, 0, x1, y1, 0, x0, y1, 0,
                         x0, y0, 0.001, x1, y0, 0.001, x1, y1, 0.001, x0, y1, 0.001]
        # texture v runs with image rows (verified by the convention test in SELFTEST.md)
        mesh.usertexcoord = [0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1]
        mesh.userface = [0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7]
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

        gripper = spec.body("gripper")
        board_body = gripper.add_body()
        board_body.name = "charuco_board"
        g = board_body.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = "charuco_quad"
        g.material = "charuco_mat"
        g.contype = g.conaffinity = 0
        g.group = 1
        g.mass = 0.0
        # backing plate: visible from behind, and used for collision tests (floor and robot)
        b = board_body.add_geom()
        b.name = "charuco_backing"
        b.type = mujoco.mjtGeom.mjGEOM_BOX
        b.size = [(x1 - x0) / 2, (y1 - y0) / 2, BACKING_THICK_M / 2]
        b.pos = [(x0 + x1) / 2, (y0 + y1) / 2, 0.0005 + BACKING_THICK_M / 2]
        b.rgba = [0.15, 0.15, 0.15, 1]
        b.group = 1
        b.mass = 0.0
        b.contype = b.conaffinity = 1
        # the board is held by the gripper: contacts with the moving jaw are not collisions
        ex = spec.add_exclude()
        ex.bodyname1, ex.bodyname2 = "charuco_board", "moving_jaw_so101_v1"

        cam = spec.worldbody.add_camera()
        cam.name = "world_cam"
        cam.fovy = 50.0
        cam.resolution = [WIDTH, HEIGHT]

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mdl = self.model
        self.site = mdl.site(SITE).id
        self.cam = mdl.camera("world_cam").id
        self.board_body = mdl.body("charuco_board").id
        self.base_body = mdl.body(BASE_BODY).id
        jids = [mdl.joint(n).id for n in ARM_JOINTS]
        self.qadr = np.array([mdl.jnt_qposadr[j] for j in jids])
        self.lo = mdl.jnt_range[jids, 0].copy()
        self.hi = mdl.jnt_range[jids, 1].copy()
        self.robot_bodies = [i for i in range(1, mdl.nbody) if i != self.board_body]
        self._renderer = None
        mujoco.mj_kinematics(mdl, self.data)
        self.T_world_base = make_T(self.data.xmat[self.base_body].reshape(3, 3).copy(),
                                   self.data.xpos[self.base_body].copy())
        self.T_base_world = inv_T(self.T_world_base)
        # gripperframe site -> gripper body (fixed)
        self.T_gbody_site = make_T(_quat2mat(mdl.site_quat[self.site]),
                                   mdl.site_pos[self.site].copy())
        self.T_site_gbody = inv_T(self.T_gbody_site)
        self.cur_T_gripper_board = np.eye(4)

    # -------------------------------------------------------- per-trial configuration
    def set_camera(self, T_base_cam: np.ndarray, fovy_deg: float) -> None:
        T_world_cam = self.T_world_base @ T_base_cam
        R_mj = T_world_cam[:3, :3] @ MJ_TO_CV  # diag is its own inverse
        self.model.cam_pos[self.cam] = T_world_cam[:3, 3]  # camera is a child of the world body
        self.model.cam_quat[self.cam] = mat2quat(R_mj)
        self.model.cam_fovy[self.cam] = fovy_deg

    def set_mount(self, T_gripper_board: np.ndarray) -> None:
        """T_gripper_board is relative to the gripperframe site; the board body hangs off the gripper body."""
        T_gbody_board = self.T_gbody_site @ T_gripper_board
        self.model.body_pos[self.board_body] = T_gbody_board[:3, 3]
        self.model.body_quat[self.board_body] = mat2quat(T_gbody_board[:3, :3])
        self.cur_T_gripper_board = T_gripper_board.copy()

    # -------------------------------------------------------- kinematics
    def _set_q(self, q: np.ndarray) -> None:
        self.data.qpos[:] = 0.0
        self.data.qpos[self.qadr] = q

    def fk(self, q: np.ndarray) -> np.ndarray:
        """T_base_gripper (gripperframe site in the base-body frame)."""
        self._set_q(q)
        mujoco.mj_kinematics(self.model, self.data)
        T_world_site = make_T(self.data.site_xmat[self.site].reshape(3, 3).copy(), self.data.site_xpos[self.site].copy())
        return self.T_base_world @ T_world_site

    def T_base_board(self, q: np.ndarray) -> np.ndarray:
        return self.fk(q) @ self.cur_T_gripper_board

    def collision_free(self, q: np.ndarray) -> bool:
        self._set_q(q)
        mujoco.mj_forward(self.model, self.data)
        return self.data.ncon == 0

    def occluded_count(self, T_base_cam: np.ndarray, pts_base: np.ndarray) -> int:
        """Rays from the camera to each point; counts points hidden by a visible robot geom (groups 0-2).
        Uses the current mjData (call collision_free/fk with the same q first)."""
        T_world_cam = self.T_world_base @ T_base_cam
        origin = T_world_cam[:3, 3]
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        gid = np.zeros(1, dtype=np.int32)
        n = 0
        for p in pts_base:
            pw = (self.T_world_base @ np.r_[p, 1.0])[:3]
            v = pw - origin
            dist = np.linalg.norm(v)
            hit = mujoco.mj_ray(self.model, self.data, origin, v / dist, geomgroup, 1, self.board_body, gid)
            if hit >= 0 and hit < dist - 1e-3:
                n += 1
        return n

    # -------------------------------------------------------- rendering
    def render(self, q: np.ndarray) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self._set_q(q)
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera=self.cam)
        return self._renderer.render().copy()  # top row first, RGB uint8

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _quat2mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def project(K: np.ndarray, T_base_cam: np.ndarray, pts_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole projection; returns (uv (N,2), depth (N,))."""
    T_cam_base = inv_T(T_base_cam)
    pc = (T_cam_base[:3, :3] @ pts_base.T).T + T_cam_base[:3, 3]
    z = pc[:, 2]
    uv = (K @ (pc / z[:, None]).T).T[:, :2]
    return uv, z


# ---------------------------------------------------------------- trial generation
@dataclass
class Trial:
    kind: str
    index: int
    images: list
    T_base_gripper: list          # measured (FK of noisy joint readings)
    K: np.ndarray
    # ---- truth: never passed to the solver ----
    T_base_cam: np.ndarray = field(repr=False)
    T_gripper_board: np.ndarray = field(repr=False)
    q_true: np.ndarray = field(repr=False)
    table_points: np.ndarray = field(repr=False)
    fovy_deg: float = 0.0
    n_partial: int = 0
    max_pair_rot_deg: float = 0.0
    min_pair_rot_deg: float = 0.0


def sample_camera(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Camera 0.5-0.8 m above the table, optical axis tilted 0-30 deg from vertical,
    looking at a point of the workspace on the table; random roll about the optical axis."""
    look = np.array([rng.uniform(0.18, 0.30), rng.uniform(-0.08, 0.08), 0.0])
    h = rng.uniform(0.5, 0.8)
    tilt = np.radians(rng.uniform(0.0, 30.0))
    az = rng.uniform(-np.pi, np.pi)
    zc = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), -np.cos(tilt)])
    pos = look - zc * (h / np.cos(tilt))
    ref = np.array([1.0, 0.0, 0.0]) if abs(zc[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    xc = np.cross(ref, zc)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.column_stack([xc, yc, zc]) @ axis_angle(np.array([0, 0, 1.0]), rng.uniform(-np.pi, np.pi))
    fovy = rng.uniform(*FOVY_RANGE_DEG)
    return make_T(R, pos), fovy  # base frame (table is the base plane z = 0)


def sample_mount(rng: np.random.Generator) -> np.ndarray:
    """Board held 1.5 cm beyond the fingertips, printed face along the gripperframe +z,
    then a random rotation (<= 15 deg, random axis) and offset (+-15 mm per axis)."""
    R0 = np.column_stack([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0]])  # x_b = y_g, y_b = x_g, z_b = -z_g
    centre_g = np.array([0.10, 0.0, 0.0])
    centre_b = np.array([GRID_W / 2, GRID_H / 2, 0.0])
    R = random_rotation_small(rng, 15.0) @ R0
    t = centre_g + rng.uniform(-0.015, 0.015, size=3) - R @ centre_b
    return make_T(R, t)


def sample_table_points(rng, K, T_base_cam, n=50) -> np.ndarray:
    """Points on the table (base z = 0) in the workspace: 0.12-0.40 m from the base axis,
    in front of the robot (|azimuth| <= 90 deg), and inside the camera image."""
    out = []
    while len(out) < n:
        r = rng.uniform(0.12, 0.40)
        a = rng.uniform(-np.pi / 2, np.pi / 2)
        p = np.array([r * np.cos(a), r * np.sin(a), 0.0])
        uv, z = project(K, T_base_cam, p[None])
        if z[0] > 0 and 0 <= uv[0, 0] <= WIDTH - 1 and 0 <= uv[0, 1] <= HEIGHT - 1:
            out.append(p)
    return np.array(out)


def _view_check(scene: Scene, K, T_base_cam, q) -> tuple[str, float]:
    """Returns ('full'|'partial'|'bad', fraction of charuco corners in view)."""
    T_bb = scene.T_base_board(q)
    corners = (T_bb[:3, :3] @ board_corners_obj().T).T + T_bb[:3, 3]
    outline = (T_bb[:3, :3] @ board_outline_obj(0.004).T).T + T_bb[:3, 3]
    outline_back = (T_bb[:3, :3] @ (board_outline_obj(BOARD_MARGIN_M) + [0, 0, BACKING_THICK_M]).T).T + T_bb[:3, 3]
    if np.min(outline_back[:, 2]) < MIN_BOARD_Z_M or np.min(outline[:, 2]) < MIN_BOARD_Z_M:
        return "bad", 0.0
    # printed face (-z_board) must face the camera
    n_face = -T_bb[:3, 2]
    to_cam = T_base_cam[:3, 3] - T_bb[:3, :3] @ np.array([GRID_W / 2, GRID_H / 2, 0]) - T_bb[:3, 3]
    cosang = n_face @ to_cam / np.linalg.norm(to_cam)
    if cosang < np.cos(np.radians(MAX_VIEW_TILT_DEG)):
        return "bad", 0.0
    uv, z = project(K, T_base_cam, outline)
    if np.any(z < 0.15):
        return "bad", 0.0
    inside = lambda u: (u[:, 0] >= IMG_MARGIN_PX) & (u[:, 0] <= WIDTH - 1 - IMG_MARGIN_PX) & \
                       (u[:, 1] >= IMG_MARGIN_PX) & (u[:, 1] <= HEIGHT - 1 - IMG_MARGIN_PX)
    uvc, _ = project(K, T_base_cam, corners)
    frac = float(np.mean(inside(uvc)))
    if np.all(inside(uv)):
        return "full", 1.0
    if 0.25 <= frac <= 0.75:
        return "partial", frac
    return "bad", frac


def _accept(scene: Scene, K, T_base_cam, q, want: str) -> bool:
    status, _ = _view_check(scene, K, T_base_cam, q)
    if status != want:
        return False
    if not scene.collision_free(q):
        return False
    T_bb = scene.T_base_board(q)
    pts = np.vstack([board_corners_obj(), board_outline_obj(0.004)])
    pts_b = (T_bb[:3, :3] @ pts.T).T + T_bb[:3, 3]
    if want == "full":
        scene.collision_free(q)  # refresh mjData for ray casting
        return scene.occluded_count(T_base_cam, pts_b) == 0
    return True


def _uniform_q(scene: Scene, rng) -> np.ndarray:
    span = scene.hi - scene.lo
    return rng.uniform(scene.lo + JOINT_MARGIN * span, scene.hi - JOINT_MARGIN * span)


def _orientation_ik(scene: Scene, q0: np.ndarray, R_goal: np.ndarray, iters: int = 30) -> np.ndarray:
    """Evaluator's own damped least squares on the gripper orientation only (for the low-variety set)."""
    q = q0.copy()
    jacr = np.zeros((3, scene.model.nv))
    span = scene.hi - scene.lo
    for _ in range(iters):
        T = scene.fk(q)
        Re = R_goal @ T[:3, :3].T
        w = np.zeros(3)
        mujoco.mju_mat2Quat(qq := np.zeros(4), Re.reshape(-1))
        mujoco.mju_quat2Vel(w, qq, 1.0)  # world-frame rotation vector
        if np.linalg.norm(w) < 1e-4:
            break
        mujoco.mj_jacSite(scene.model, scene.data, None, jacr, scene.site)
        J = scene.T_base_world[:3, :3] @ jacr[:, scene.qadr]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), w)
        q = np.clip(q + dq, scene.lo + JOINT_MARGIN * span, scene.hi - JOINT_MARGIN * span)
    return q


def select_poses(scene: Scene, rng, K, T_base_cam, n: int, mode: str, n_partial: int = 0,
                 max_samples: int = 400_000) -> list[np.ndarray]:
    """mode 'spread': pairwise gripper rotation >= MIN_PAIR_ROT_DEG;
    mode 'low_variety': every orientation within LOW_VARIETY_HALF_DEG of a centre orientation."""
    chosen: list[np.ndarray] = []
    rots: list[np.ndarray] = []
    if mode == "spread":
        tries = 0
        while len(chosen) < n - n_partial:
            tries += 1
            if tries > max_samples:
                raise RuntimeError("pose selection: not enough spread poses")
            q = _uniform_q(scene, rng)
            R = scene.fk(q)[:3, :3]
            if any(rot_angle_deg(R, Ro) < MIN_PAIR_ROT_DEG for Ro in rots):
                continue
            if _accept(scene, K, T_base_cam, q, "full"):
                chosen.append(q)
                rots.append(R)
        tries = 0
        while len(chosen) < n:  # partly out of view, still spread from the others
            tries += 1
            if tries > max_samples:
                raise RuntimeError("pose selection: not enough partial poses")
            q = _uniform_q(scene, rng)
            R = scene.fk(q)[:3, :3]
            if any(rot_angle_deg(R, Ro) < MIN_PAIR_ROT_DEG for Ro in rots):
                continue
            if _accept(scene, K, T_base_cam, q, "partial"):
                chosen.append(q)
                rots.append(R)
        return chosen
    if mode == "low_variety":
        tries = 0
        while True:  # a centre pose with the board in full view
            tries += 1
            if tries > max_samples:
                raise RuntimeError("pose selection: no centre pose")
            qc = _uniform_q(scene, rng)
            if _accept(scene, K, T_base_cam, qc, "full"):
                break
        Rc = scene.fk(qc)[:3, :3]
        chosen, tries = [qc], 0
        span = scene.hi - scene.lo
        while len(chosen) < n:
            tries += 1
            if tries > 20_000:
                raise RuntimeError("pose selection: not enough low-variety poses")
            q0 = np.clip(qc + rng.normal(scale=0.35, size=5), scene.lo + JOINT_MARGIN * span, scene.hi - JOINT_MARGIN * span)
            R_goal = Rc @ random_rotation_small(rng, LOW_VARIETY_HALF_DEG * 0.8)
            q = _orientation_ik(scene, q0, R_goal)
            if rot_angle_deg(scene.fk(q)[:3, :3], Rc) > LOW_VARIETY_HALF_DEG:
                continue
            # position variety: board centre at least 3 cm from every chosen pose
            c = scene.T_base_board(q)[:3, 3]
            if any(np.linalg.norm(c - scene.T_base_board(o)[:3, 3]) < 0.03 for o in chosen):
                continue
            if _accept(scene, K, T_base_cam, q, "full"):
                chosen.append(q)
        return chosen
    raise ValueError(mode)


def make_trial(scene: Scene, seed_seq, kind: str, index: int, n_poses: int = 15,
               img_sigma: float = 2.0, joint_sigma_deg: float = 0.05,
               mode: str = "spread", n_partial: int = 0) -> Trial:
    rng = np.random.default_rng(seed_seq)
    for _attempt in range(20):  # a rare camera pose may leave too little room; draw a new one
        T_base_cam, fovy = sample_camera(rng)
        T_gripper_board = sample_mount(rng)
        K = K_from_fovy(fovy)
        scene.set_camera(T_base_cam, fovy)
        scene.set_mount(T_gripper_board)
        try:
            qs = select_poses(scene, rng, K, T_base_cam, n_poses, mode, n_partial,
                              max_samples=60_000)
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError(f"could not build trial {kind}#{index}")
    order = rng.permutation(len(qs))  # partial-view images are not always last
    qs = [qs[i] for i in order]
    images, T_meas = [], []
    for q in qs:
        img = scene.render(q)
        if img_sigma > 0:
            img = np.clip(np.rint(img.astype(np.float64) + rng.normal(0.0, img_sigma, img.shape)), 0, 255).astype(np.uint8)
        images.append(img)
        q_meas = q + np.radians(rng.normal(0.0, joint_sigma_deg, size=5)) if joint_sigma_deg > 0 else q.copy()
        T_meas.append(scene.fk(q_meas))
    Rs = [scene.fk(q)[:3, :3] for q in qs]
    pair = [rot_angle_deg(Rs[i], Rs[j]) for i in range(len(Rs)) for j in range(i + 1, len(Rs))]
    return Trial(kind=kind, index=index, images=images, T_base_gripper=T_meas, K=K,
                 T_base_cam=T_base_cam, T_gripper_board=T_gripper_board, q_true=np.array(qs),
                 table_points=sample_table_points(rng, K, T_base_cam), fovy_deg=fovy,
                 n_partial=n_partial, max_pair_rot_deg=max(pair), min_pair_rot_deg=min(pair))
