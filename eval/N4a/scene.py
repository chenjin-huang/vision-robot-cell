"""N4a evaluation scene: the N3 pick-and-place scene seen by the N2 eye-to-hand camera.

Owner: evaluator. Builders must not import this module from src/.

Reuse, not copies:
  * box, target and N3 trial parameters ... eval/N3/scene.py (make_trial, Scene, run_trial)
  * camera pose, fovy, K, calibration images, board, noise ... eval/N2/scene.py
  * calibration ... vrc.handeye.calibrate (N2, unchanged)

What is new here: a render-only model of the N3 cell (arm, table, box; no target-zone marker) with a
world camera, a random box colour and random lighting; the arm parked away from the workspace; the
"box fully in view" check; and the per-trial calibration run on 15 N2 images of the same camera.

Frames: base frame = world (checked by eval/N3/scene.Scene); table surface at z = 0; OpenCV camera frame
(x right, y down, z forward), converted to MuJoCo's camera frame as in eval/N2.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import subprocess  # noqa: E402
import types  # noqa: E402

# ---------------------------------------------------------------- pinned project code
# The chain under test is camera -> calibration -> locate -> pick and place. Only `locate` is the builder's.
# Calibration (N2) and the pick-and-place policy (N3) are loaded from the commits that passed their gates,
# straight from git, so later edits in src/ cannot change them. Same for N1's ik/kinematics they use.
PINNED = {  # module: (commit, path)
    "kinematics": ("a9c24fe", "src/vrc/kinematics.py"),
    "ik": ("a9c24fe", "src/vrc/ik.py"),
    "handeye": ("aebe732", "src/vrc/handeye.py"),      # N2 gate pass
    "pickplace": ("b9de379", "src/vrc/pickplace.py"),  # N3 gate pass
}


def _load_pinned():
    if "vrc_pinned" in sys.modules:
        return sys.modules["vrc_pinned"]
    pkg = types.ModuleType("vrc_pinned")
    pkg.__path__ = []
    pkg.blob = {}
    sys.modules["vrc_pinned"] = pkg
    for name, (commit, path) in PINNED.items():
        src = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=REPO, check=True, capture_output=True,
                             text=True).stdout
        pkg.blob[name] = subprocess.run(["git", "rev-parse", f"{commit}:{path}"], cwd=REPO, check=True,
                                        capture_output=True, text=True).stdout.strip()
        src = src.replace("from vrc import", "from vrc_pinned import").replace("from vrc.", "from vrc_pinned.")
        mod = types.ModuleType(f"vrc_pinned.{name}")
        mod.__file__ = f"git:{commit}:{path}"
        sys.modules[mod.__name__] = mod
        exec(compile(src, mod.__file__, "exec"), mod.__dict__)  # noqa: S102 - project code at a fixed commit
        setattr(pkg, name, mod)
    return pkg


VRC = _load_pinned()

from eval.N2 import scene as S2  # noqa: E402
from eval.N3 import scene as S3  # noqa: E402

S3.vrc_ik, S3.vrc_kin = VRC.ik, VRC.kinematics   # N3's reachability checks use the pinned N1 code too

WIDTH, HEIGHT = S2.WIDTH, S2.HEIGHT          # 1280 x 960
IMG_SIGMA = 2.0                              # grey levels, box image (specs/N4a.md)
CAL_IMG_SIGMA = 2.0                          # N2's noise for the calibration images
CAL_JOINT_SIGMA_DEG = 0.05
N_CAL_IMAGES = 15

# Arm parked for the box image: turned to the pan limit side (box azimuths are within +-60 deg), the
# other joints as in N3's home pose. It can still be partly in the image; it never hides the box.
PARK_Q = np.array([1.90, -1.2, 1.0, 1.2, 0.0, 0.6])

TABLE_RGB = np.array([0.55, 0.45, 0.35])     # N3's table colour (checked against the N3 model at load time)
COLOUR_MIN_DIST = 0.30                       # normal trials: box rgb at least this far from the table rgb ...
CHROMA_MIN_DIST = 0.05                       # ... and its chromaticity (r, g) = (R, G) / (R + G + B) this far from the
                                             # table's (a darker or lighter brown is "close to the table's colour")
COLOUR_NEAR_RANGE = (0.06, 0.12)             # stress "colour close to the table"
VIEW_MARGIN_PX = 10.0                        # "fully in view": all 8 corners at least this far inside
MAX_CAMERA_DRAWS = 400


# ---------------------------------------------------------------- appearance sampling
def chroma_dist(c: np.ndarray) -> float:
    a, b = c[:2] / max(c.sum(), 1e-9), TABLE_RGB[:2] / TABLE_RGB.sum()
    return float(np.linalg.norm(a - b))


def sample_colour(rng, near_table: bool = False) -> np.ndarray:
    while True:
        c = rng.uniform(0.0, 1.0, size=3)
        dist = np.linalg.norm(c - TABLE_RGB)
        if near_table and COLOUR_NEAR_RANGE[0] <= dist <= COLOUR_NEAR_RANGE[1]:
            return c
        if not near_table and dist >= COLOUR_MIN_DIST and chroma_dist(c) >= CHROMA_MIN_DIST:
            return c
        if near_table:   # draw directly around the table colour (uniform in a shell)
            v = rng.normal(size=3)
            c = TABLE_RGB + v / np.linalg.norm(v) * rng.uniform(*COLOUR_NEAR_RANGE)
            if np.all((c >= 0) & (c <= 1)):
                return c


def sample_lighting(rng, kind: str = "normal") -> dict:
    """Key light = the scene's directional light (direction from the zenith angle and azimuth), plus the
    headlight as fill (diffuse) and ambient. Brightness b scales all three."""
    az = rng.uniform(-np.pi, np.pi)
    if kind == "normal":
        zen, b = rng.uniform(0, 45), rng.uniform(0.7, 1.2)
        key, fill, amb, spec = 0.6 * b, 0.25 * b, 0.25 * b, (0.0, 0.3)
    elif kind == "dim":
        zen, b = rng.uniform(0, 45), rng.uniform(0.25, 0.40)
        key, fill, amb, spec = 0.6 * b, 0.25 * b, 0.25 * b, (0.0, 0.3)
    elif kind == "harsh":   # low, strong sun; almost no fill; shiny box
        zen, b = rng.uniform(45, 65), 1.0
        key, fill, amb, spec = 1.3, 0.05, 0.08, (0.6, 0.9)
    else:
        raise ValueError(kind)
    z = np.radians(zen)
    return {"kind": kind, "zenith_deg": float(zen), "azimuth_deg": float(np.degrees(az)), "brightness": float(b),
            "dir": [-np.sin(z) * np.cos(az), -np.sin(z) * np.sin(az), -np.cos(z)],
            "key": float(key), "fill": float(fill), "ambient": float(amb),
            "box_specular": float(rng.uniform(*spec)), "box_shininess": float(rng.uniform(0.1, 0.8))}


# ---------------------------------------------------------------- render model
def build_render_model(tp: S3.TrialParams, with_box: bool, colour: np.ndarray, light: dict) -> mujoco.MjModel:
    """Arm + table (as in N3) + static box + world camera; no target-zone marker, no physics needed."""
    spec = mujoco.MjSpec.from_file(str(S3.SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = WIDTH, HEIGHT
    spec.visual.headlight.diffuse = [light["fill"]] * 3
    spec.visual.headlight.ambient = [light["ambient"]] * 3
    spec.geom("floor").pos = [0.0, 0.0, -0.75]
    tb = spec.worldbody.add_geom()
    tb.name = "table"
    tb.type = mujoco.mjtGeom.mjGEOM_BOX
    tb.size = [0.35, 0.45, 0.015]
    tb.pos = [0.15, 0.0, S3.TABLE_TOP_Z - 0.015]
    tb.rgba = [*TABLE_RGB, 1.0]
    lt = spec.worldbody.lights[0]
    lt.dir = light["dir"]
    lt.diffuse = [light["key"]] * 3
    lt.specular = [0.2] * 3
    if with_box:
        mat = spec.add_material()
        mat.name = "box_mat"
        mat.rgba = [*colour, 1.0]
        mat.specular, mat.shininess, mat.reflectance = light["box_specular"], light["box_shininess"], 0.0
        b = spec.worldbody.add_body()
        b.name = "box"
        b.pos = list(tp.box_pos)
        b.quat = list(S3.mat2quat(S3.rot_z(tp.box_yaw)))
        g = b.add_geom()
        g.name = "box"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.size = list(tp.size / 2.0)
        g.material = "box_mat"
        g.contype = g.conaffinity = 0
    cam = spec.worldbody.add_camera()
    cam.name = "world_cam"
    cam.resolution = [WIDTH, HEIGHT]
    return spec.compile()


def box_corners(tp: S3.TrialParams, shrink: float = 0.0) -> np.ndarray:
    h = tp.size / 2.0 - shrink
    c = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return (S3.rot_z(tp.box_yaw) @ c.T).T + tp.box_pos


class Renderer:
    """One render model per trial (box size and colour differ), the camera set as in eval/N2."""

    def __init__(self, tp, with_box, colour, light, T_base_cam, fovy_deg):
        self.m = build_render_model(tp, with_box, colour, light)
        self.d = mujoco.MjData(self.m)
        cid = self.m.camera("world_cam").id
        R_mj = T_base_cam[:3, :3] @ S2.MJ_TO_CV
        self.m.cam_pos[cid] = T_base_cam[:3, 3]
        self.m.cam_quat[cid] = S2.mat2quat(R_mj)
        self.m.cam_fovy[cid] = fovy_deg
        self.cid = cid
        qadr = [self.m.jnt_qposadr[self.m.joint(n).id] for n in S3.JOINTS]
        self.d.qpos[qadr] = PARK_Q
        mujoco.mj_forward(self.m, self.d)
        self.T_base_cam = T_base_cam

    def occluded(self, pts: np.ndarray) -> int:
        """Rays camera -> point; counts points hidden by any visible geom other than the box."""
        origin = self.T_base_cam[:3, 3]
        bex = self.m.body("box").id if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "box") >= 0 else -1
        gid = np.zeros(1, dtype=np.int32)
        n = 0
        for p in pts:
            v = p - origin
            dist = np.linalg.norm(v)
            hit = mujoco.mj_ray(self.m, self.d, origin, v / dist, np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, bex, gid)
            if 0 <= hit < dist - 1e-4:
                n += 1
        return n

    def render(self) -> np.ndarray:
        with mujoco.Renderer(self.m, height=HEIGHT, width=WIDTH) as r:
            r.update_scene(self.d, camera=self.cid)
            return r.render().copy()


def add_noise(img: np.ndarray, rng, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    return np.clip(np.rint(img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)), 0, 255).astype(np.uint8)


def view_status(tp, K, T_base_cam) -> tuple[str, int]:
    """('full' | 'partial' | 'out', corners inside) for the 8 box corners (VIEW_MARGIN_PX inside the image)."""
    uv, z = S2.project(K, T_base_cam, box_corners(tp))
    m = VIEW_MARGIN_PX
    inside = (z > 0.05) & (uv[:, 0] >= m) & (uv[:, 0] <= WIDTH - 1 - m) & (uv[:, 1] >= m) & (uv[:, 1] <= HEIGHT - 1 - m)
    n = int(inside.sum())
    return ("full" if n == 8 else "partial" if 1 <= n <= 7 else "out"), n


def turn_to_border(tp, K, T_cam, rng) -> np.ndarray:
    """Partly-out-of-view stress: rotate the camera about its own centre (smallest rotation) so that the box
    centre projects onto a random image border, shifted along the normal by U(-0.3, 0.3) x the box size in px."""
    uv, _ = S2.project(K, T_cam, box_corners(tp))
    c, _ = S2.project(K, T_cam, tp.box_pos[None])
    ext = float(np.max(uv.max(0) - uv.min(0)))
    side = int(rng.integers(4))
    off = rng.uniform(-0.3, 0.3) * ext
    along = rng.uniform(0.2, 0.8)
    tgt = [np.array([off, along * (HEIGHT - 1)]), np.array([WIDTH - 1 - off, along * (HEIGHT - 1)]),
           np.array([along * (WIDTH - 1), off]), np.array([along * (WIDTH - 1), HEIGHT - 1 - off])][side]
    Ki = np.linalg.inv(K)
    a = Ki @ np.r_[tgt, 1.0]
    b = Ki @ np.r_[c[0], 1.0]
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, cs = np.cross(a, b), float(a @ b)
    Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Q = np.eye(3) + Vx + Vx @ Vx / (1.0 + cs)          # Q a = b
    T = T_cam.copy()
    T[:3, :3] = T_cam[:3, :3] @ Q
    return T


# ---------------------------------------------------------------- calibration images (N2) for a given camera
def calibration_set(s2: S2.Scene, rng, T_base_cam, fovy):
    """15 N2 calibration images of this camera (N2's pose rules and noise). None if N2's pose selection fails."""
    K = S2.K_from_fovy(fovy)
    T_gb = S2.sample_mount(rng)
    s2.set_camera(T_base_cam, fovy)
    s2.set_mount(T_gb)
    try:
        qs = S2.select_poses(s2, rng, K, T_base_cam, N_CAL_IMAGES, "spread", 0, max_samples=60_000)
    except RuntimeError:
        return None
    qs = [qs[i] for i in rng.permutation(len(qs))]
    imgs, Tg = [], []
    for q in qs:
        imgs.append(add_noise(s2.render(q), rng, CAL_IMG_SIGMA))
        Tg.append(s2.fk(q + np.radians(rng.normal(0.0, CAL_JOINT_SIGMA_DEG, size=5))))
    return imgs, Tg, K


# ---------------------------------------------------------------- one N4a trial
@dataclass
class Trial:
    kind: str                 # main / empty / smoke / smoke_empty / stress kind
    index: int
    has_box: bool
    image: np.ndarray = field(repr=False)
    K: np.ndarray = field(repr=False)
    T_base_cam_est: np.ndarray = field(repr=False)   # from vrc.handeye.calibrate (or the truth when calibrate=False)
    object_size: np.ndarray = field(repr=False)
    # ---- truth: never passed to locate ----
    tp: S3.TrialParams = field(repr=False)
    T_base_cam: np.ndarray = field(repr=False)
    fovy_deg: float = 0.0
    colour: np.ndarray = field(default=None, repr=False)
    light: dict = field(default_factory=dict)
    corners_in_view: int = 8
    camera_draws: int = 0
    cal_failures: int = 0     # camera draws dropped because calibrate raised or N2 pose selection failed
    cal_t_err_m: float = float("nan")
    cal_r_err_deg: float = float("nan")
    cal_table_err_m: float = float("nan")   # calibration error at the true box position (table plane), horizontal
    calibrated: bool = True


def make_trial(scn: "Scene", seed_seq, kind: str, index: int, *, has_box: bool = True, calibrate: bool = True,
               img_sigma: float = IMG_SIGMA, light_kind: str = "normal", colour_near: bool = False,
               view: str = "full", smoke_box: dict | None = None) -> Trial:
    seq = list(seed_seq)
    if smoke_box is None:
        tp = S3.make_trial(scn.s3, seq, "main", index)
    else:
        tp = S3.make_trial(scn.s3, seq, "smoke", index, noise=False, **smoke_box)
    rng = np.random.default_rng(seq + [10])
    colour = sample_colour(rng, near_table=colour_near)
    light = sample_lighting(rng, light_kind)
    cal_rng = np.random.default_rng(seq + [12])
    cal_fail = 0
    for draw in range(1, MAX_CAMERA_DRAWS + 1):
        T_cam, fovy = S2.sample_camera(rng)
        K = S2.K_from_fovy(fovy)
        if view == "partial":   # turn the camera about its centre so the box centre sits on an image border
            if view_status(tp, K, T_cam)[0] != "full":
                continue
            T_cam = turn_to_border(tp, K, T_cam, rng)
        status, n_in = view_status(tp, K, T_cam)
        if status != view:
            continue
        rend = Renderer(tp, True, colour, light, T_cam, fovy)   # box present for the occlusion test
        if view == "full" and rend.occluded(box_corners(tp, shrink=0.001)) > 0:
            continue
        if calibrate:
            cal = calibration_set(scn.s2, cal_rng, T_cam, fovy)
            if cal is None:
                cal_fail += 1
                continue
            try:
                T_est = np.asarray(scn.calibrate(cal[0], cal[1], cal[2], dict(S2.BOARD)), dtype=np.float64)
            except Exception:  # noqa: BLE001 - calibration failure: draw another camera (counted)
                cal_fail += 1
                continue
        else:
            T_est = T_cam.copy()
        break
    else:
        raise RuntimeError(f"no usable camera for {kind}#{index}")
    if not has_box:
        rend = Renderer(tp, False, colour, light, T_cam, fovy)
    img = add_noise(rend.render(), np.random.default_rng(seq + [11]), img_sigma)
    tr = Trial(kind=kind, index=index, has_box=has_box, image=img, K=K, T_base_cam_est=T_est,
               object_size=tp.size.copy(), tp=tp, T_base_cam=T_cam, fovy_deg=float(fovy), colour=colour, light=light,
               corners_in_view=n_in, camera_draws=draw, cal_failures=cal_fail, calibrated=calibrate)
    tr.cal_t_err_m = float(np.linalg.norm(T_est[:3, 3] - T_cam[:3, 3]))
    tr.cal_r_err_deg = S2.rot_angle_deg(T_est[:3, :3], T_cam[:3, :3])
    # where a point of the table under the box ends up when mapped through the estimate (true cam -> est base)
    p = np.r_[tp.box_pos[:2], S3.TABLE_TOP_Z, 1.0]
    q = T_est @ S2.inv_T(T_cam) @ p
    tr.cal_table_err_m = float(np.linalg.norm(q[:2] - p[:2]))
    return tr


class Scene:
    def __init__(self):
        self.calibrate = VRC.handeye.calibrate
        self.s3 = S3.Scene()
        self.s2 = S2.Scene()
        g = self.s3.policy_model.geom("table")
        if (np.max(np.abs(g.size - [0.35, 0.45, 0.015])) > 1e-12 or np.max(np.abs(g.pos - [0.15, 0.0, -0.015])) > 1e-12
                or np.max(np.abs(g.rgba[:3] - TABLE_RGB)) > 1e-6):
            raise RuntimeError("the N4a render table no longer matches the N3 table")
