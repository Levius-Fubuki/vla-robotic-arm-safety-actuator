"""Deterministic MockRobot — shared mathematical model for all candidates.

State update is exactly ``q[t+1] = q[t] + q_dot[t] * dt`` with perfect tracking.
It rejects non-finite commands and any state outside the joint position limits.
Simplifications (per the brief): no acceleration/torque/inertia/friction/delay.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .config import JOINT_LIMITS_HIGH, JOINT_LIMITS_LOW, N_JOINTS


class MockRobot:
    """Deterministic, kinematic-only UR5 stand-in."""

    def __init__(
        self,
        q0: Sequence[float],
        joint_limits: Tuple[Sequence[float], Sequence[float]] = (JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH),
    ):
        self.q = np.asarray(q0, dtype=float).reshape(-1)
        if self.q.shape[0] != N_JOINTS:
            raise ValueError(f"q0 must have {N_JOINTS} joints, got {self.q.shape[0]}")
        if not np.all(np.isfinite(self.q)):
            raise ValueError("q0 must be finite")
        low, high = joint_limits
        self.joint_limits = (np.asarray(low, dtype=float), np.asarray(high, dtype=float))
        if not self._inside(self.q):
            raise ValueError("initial joint state outside limits")

    def _inside(self, q: np.ndarray) -> bool:
        low, high = self.joint_limits
        return bool(np.all(q >= low) and np.all(q <= high))

    def get_joint_state(self) -> np.ndarray:
        return self.q.copy()

    def step(self, q_dot: Sequence[float], dt: float) -> np.ndarray:
        q_dot = np.asarray(q_dot, dtype=float).reshape(-1)
        if q_dot.shape != (N_JOINTS,):
            raise ValueError(f"invalid command shape {q_dot.shape}; expected ({N_JOINTS},)")
        if not np.all(np.isfinite(q_dot)):
            raise ValueError("non-finite command")
        if dt <= 0:
            raise ValueError("dt must be > 0")

        q_next = self.q + q_dot * dt
        if not self._inside(q_next):
            raise ValueError("joint limit violation")
        self.q = q_next
        return self.q.copy()
