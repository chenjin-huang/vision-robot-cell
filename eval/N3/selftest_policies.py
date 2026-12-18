"""Deliberately broken policies for the N3 harness self-test (evaluator-owned, never used in a gate).

  NeverClosePolicy   : the reference script, but the gripper never closes. Reports "done" at the end.
  FixedPointPolicy   : ignores the task; goes to a fixed point on the table, closes, lifts, opens there,
                       reports "done".
  DoneImmediatelyPolicy : holds the home pose and reports "done" at once.

Probe (must PASS the miss-trials check, proving it can say yes):
  GraspCheckPolicy   : the reference script plus one grasp check. 0.1 s after the close segment ends it
                       reads obs["q"][5] once; below GRASP_EMPTY_Q5 (= "closed on nothing" per the spec's
                       gripper facts) it returns "failed", otherwise it carries on exactly like the reference.
"""
from __future__ import annotations

import numpy as np

from eval.N3 import reference_scripted as ref
from eval.N3 import scene as S


class NeverClosePolicy(ref.ReferenceScriptedPolicy):
    def reset(self, task: dict) -> None:
        super().reset(task)
        o = ref.GRIP_OPEN
        self.segments = [(a, b, o, o, t) for a, b, _, _, t in self.segments]


class FixedPointPolicy(ref.ReferenceScriptedPolicy):
    FIXED = {"T_base_object_est": S.make_T(np.eye(3), np.array([0.22, 0.0, 0.0125])),
             "object_size": np.array([0.0225, 0.0275, 0.025]),
             "place_target": np.array([0.22, 0.0, 0.0]),
             "place_tolerance": S.PLACE_TOL, "table_height": S.TABLE_TOP_Z}

    def reset(self, task: dict) -> None:
        super().reset(self.FIXED)   # the task is ignored


class DoneImmediatelyPolicy:
    def __init__(self, model) -> None:
        self.model = model

    def reset(self, task: dict) -> None:
        pass

    def act(self, obs: dict) -> np.ndarray:
        return S.HOME_Q.copy()

    def status(self) -> str:
        return "done"


GRASP_EMPTY_Q5 = -0.12   # rad: midway between "closed on nothing" (-0.170) and the narrowest box (>= -0.067), specs/N3.md


class GraspCheckPolicy(ref.ReferenceScriptedPolicy):
    def reset(self, task: dict) -> None:
        super().reset(task)
        self.t_check = sum(sg[4] for sg in self.segments[:3]) + 0.1   # to pre, down, close; then 0.1 s
        self.checked = False

    def act(self, obs: dict) -> np.ndarray:
        q = super().act(obs)
        if not self.checked and obs["t"] >= self.t_check:
            self.checked = True
            if float(obs["q"][5]) < GRASP_EMPTY_Q5:
                self._status = "failed"
        return q
