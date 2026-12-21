"""N4b defect detector: PatchCore-style scoring on a TensorRT FP16 engine.

Torch-free: this module uses only numpy, OpenCV, TensorRT and cuda-bindings.
The engine is built by ``python -m vrc.defect_train`` (see defect_train.py).
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

CATEGORIES = ("metal_nut", "screw", "transistor")
INPUT_SIZE = 256           # images are resized (whole frame, no crop) to INPUT_SIZE x INPUT_SIZE
ENGINE_FILE = "model.engine"
META_FILE = "meta.json"

# Threshold rule parameters (see threshold_rule and NOTES_N4b.md).
Z_LO = 1.645   # never below median + 1.645 robust sigma of the calibration goods (~5% false reject)
Z_HI = 3.0     # never above median + 3 robust sigma (keeps the threshold near the good side)
GRID = 512


def preprocess(image: np.ndarray) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> float32 (1, 3, S, S) in 0..255. Normalisation is inside the engine."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected RGB (H, W, 3), got {image.shape}")
    small = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32)


def _check(err):
    """cuda-bindings return (err, *values); raise on error, return the values."""
    if isinstance(err, tuple):
        code, rest = err[0], err[1:]
    else:
        code, rest = err, ()
    if int(code) != 0:
        raise RuntimeError(f"CUDA error {code}")
    if len(rest) == 1:
        return rest[0]
    return rest


class _TrtRunner:
    """Minimal TensorRT runner: one float32 input, one float32 output, batch 1."""

    def __init__(self, engine_path: str) -> None:
        import tensorrt as trt
        from cuda.bindings import runtime as cudart

        self._cudart = cudart
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        with open(engine_path, "rb") as f:
            self._engine = self._runtime.deserialize_cuda_engine(f.read())
        if self._engine is None:
            raise RuntimeError(f"could not load TensorRT engine {engine_path}")
        self._context = self._engine.create_execution_context()

        names = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        ins = [n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outs = [n for n in names if self._engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        assert len(ins) == 1 and len(outs) == 1, (ins, outs)
        self._in_name, self._out_name = ins[0], outs[0]
        self.in_shape = tuple(self._engine.get_tensor_shape(self._in_name))
        self.out_shape = tuple(self._engine.get_tensor_shape(self._out_name))
        self._in_nbytes = int(np.prod(self.in_shape)) * 4
        self._out_nbytes = int(np.prod(self.out_shape)) * 4

        self._stream = _check(cudart.cudaStreamCreate())
        self._d_in = _check(cudart.cudaMalloc(self._in_nbytes))
        self._d_out = _check(cudart.cudaMalloc(self._out_nbytes))
        self._h_out = np.empty(self.out_shape, dtype=np.float32)
        self._context.set_tensor_address(self._in_name, int(self._d_in))
        self._context.set_tensor_address(self._out_name, int(self._d_out))

    def run(self, x: np.ndarray) -> np.ndarray:
        cudart = self._cudart
        x = np.ascontiguousarray(x, dtype=np.float32)
        assert x.nbytes == self._in_nbytes, (x.shape, self.in_shape)
        _check(cudart.cudaMemcpyAsync(self._d_in, x.ctypes.data, self._in_nbytes,
                                      cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self._stream))
        if not self._context.execute_async_v3(int(self._stream)):
            raise RuntimeError("TensorRT execution failed")
        _check(cudart.cudaMemcpyAsync(self._h_out.ctypes.data, self._d_out, self._out_nbytes,
                                      cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self._stream))
        _check(cudart.cudaStreamSynchronize(self._stream))
        return self._h_out.copy()

    def __del__(self):
        try:
            cudart = self._cudart
            cudart.cudaFree(self._d_in)
            cudart.cudaFree(self._d_out)
            cudart.cudaStreamDestroy(self._stream)
        except Exception:
            pass


class DefectDetector:
    def __init__(self, category: str, model_dir: str) -> None:
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}")
        self.category = category
        self.model_dir = model_dir
        meta_path = os.path.join(model_dir, META_FILE)
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            if meta.get("category") != category:
                raise ValueError(f"model_dir is for {meta.get('category')!r}, not {category!r}")
        self._runner = _TrtRunner(os.path.join(model_dir, ENGINE_FILE))
        self.threshold: float | None = None

    def score(self, image: np.ndarray) -> float:
        out = self._runner.run(preprocess(image))
        return float(out.reshape(-1)[0])

    def calibrate(self, images: list[np.ndarray], labels: np.ndarray) -> None:
        labels = np.asarray(labels).astype(np.int64).reshape(-1)
        if len(images) != len(labels):
            raise ValueError("images and labels differ in length")
        scores = np.array([self.score(im) for im in images], dtype=np.float64)
        self.threshold = threshold_rule(scores[labels == 0], scores[labels == 1])

    def predict(self, image: np.ndarray) -> int:
        if self.threshold is None:
            raise RuntimeError("predict() called before calibrate()")
        return int(self.score(image) > self.threshold)


def _norm_sf(z: np.ndarray) -> np.ndarray:
    """Upper tail of the standard normal, P(Z > z)."""
    from math import erfc, sqrt
    return np.array([0.5 * erfc(v / sqrt(2.0)) for v in np.ravel(z)]).reshape(np.shape(z))


def threshold_rule(good: np.ndarray, bad: np.ndarray) -> float:
    """Decision threshold from labelled calibration scores (robust, weighs both error rates).

    1. Robust model of the good scores: centre = median, scale = 1.4826 * MAD with a
       small-sample correction, so one outlying good image does not move it.
    2. Estimated false reject FR(t) = normal tail of that model above t.
       Estimated escape ESC(t) = smoothed share of calibration defects at or below t
       (Gaussian kernel, bandwidth = the good scale), so it changes gradually rather
       than jumping at single defects.
    3. t = argmin FR(t) + ESC(t) over the band [median + Z_LO*s, median + Z_HI*s].
       The band keeps the false-reject estimate between ~0.1% and ~5% whatever the
       defects do, and no single image (good or defective) can push t outside it.
    """
    good = np.sort(np.asarray(good, dtype=np.float64))
    bad = np.asarray(bad, dtype=np.float64)
    if good.size == 0:
        if bad.size == 0:
            raise ValueError("empty calibration set")
        return float(np.nextafter(bad.min(), -np.inf))
    med = float(np.median(good))
    n = good.size
    mad = float(np.median(np.abs(good - med)))
    s = 1.4826 * mad * (n / (n - 0.8) if n > 1 else 1.0)
    if not s > 0:                         # degenerate (identical goods): fall back to spread
        s = float(good.std(ddof=1)) if n > 1 else 0.0
    if not s > 0:
        s = max(abs(med), 1.0) * 1e-3
    lo, hi = med + Z_LO * s, med + Z_HI * s
    if bad.size == 0:
        return float(hi)
    t = np.linspace(lo, hi, GRID)
    fr = _norm_sf((t - med) / s)
    esc = _norm_sf((bad[None, :] - t[:, None]) / s).mean(axis=1)   # P(defect score <= t), smoothed
    cost = fr + esc
    return float(t[int(np.argmin(cost))])
