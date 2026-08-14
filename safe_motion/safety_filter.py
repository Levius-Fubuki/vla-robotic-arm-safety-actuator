"""Nominal control + fail-safe safety filter.

Pipeline per control point:
    q_dot_nom = clip((q_target - q)/dt, +/-vmax)
    q_dot_safe = safety_filter(q, q_dot_nom, workspace, dt)

The filter keeps the *direction* of the nominal velocity and finds the largest
scalar ``s in [0, 1]`` such that the candidate next state
``q_next = q + s * q_dot_nom * dt`` is full-body safe (workspace + joint limits),
checked at several sub-steps along the swept motion. This is velocity scaling
(方案 A in the brief) refined to a continuous scale via binary search, which
subsumes the discrete {1, .75, .5, .25, 0} grid and yields the maximal safe
motion closest to the nominal action.

Fail-safe contract (hard requirement of the assignment):
    * if no safe scale exists (even s=0 is unsafe) -> return zero velocity;
    * if anything inside the filter raises / is non-finite / no-solution ->
      return zero velocity.
The original VLA action is NEVER forwarded when the filter cannot guarantee
safety.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .config import (
    JOINT_LIMITS_HIGH,
    JOINT_LIMITS_LOW,
    MAX_JOINT_VELOCITY,
    N_FILTER_SUBSTEPS,
    N_JOINTS,
    SCALE_TOLERANCE,
)
from .geometry import Workspace, check_full_body_safety

_ZERO = np.zeros(N_JOINTS)


@dataclass
class FilterResult:
    """Outcome of one safety-filter call."""

    q_dot: np.ndarray         # the safe velocity to command (rad/s)
    scale: float              # velocity scale actually applied, in [0, 1]
    stopped: bool             # True iff q_dot is all-zero
    modified: bool            # True iff scale < 1 (nominal action was changed)
    reason: str               # short diagnostic string

    def as_dict(self) -> dict:
        return {
            "scale": float(self.scale),
            "stopped": bool(self.stopped),
            "modified": bool(self.modified),
            "reason": self.reason,
        }


def nominal_control(
    q: Sequence[float],
    q_target: Sequence[float],
    dt: float,
    vmax: float = MAX_JOINT_VELOCITY,
) -> np.ndarray:
    """Nominal joint velocity toward an absolute target, clipped to +/-vmax."""
    q = np.asarray(q, dtype=float)
    q_target = np.asarray(q_target, dtype=float)
    if dt <= 0:
        raise ValueError("dt must be > 0")
    q_dot = (q_target - q) / dt
    return np.clip(q_dot, -vmax, vmax)


def inside_joint_limits(q: Sequence[float]) -> bool:
    """True iff q is inside the configured joint position box."""
    q = np.asarray(q, dtype=float)
    return bool(np.all(q >= JOINT_LIMITS_LOW) and np.all(q <= JOINT_LIMITS_HIGH))


def _candidate_feasible(
    q: np.ndarray,
    q_dot: np.ndarray,
    dt: float,
    scale: float,
    workspace: Workspace,
    substeps: int,
) -> bool:
    """Is moving with ``scale`` of q_dot for one step full-body safe?

    Checks the swept motion at ``substeps+1`` configurations from q to q_next
    (inclusive), plus the joint-limit box on the endpoint.
    """
    delta = scale * q_dot * dt
    q_next = q + delta
    if not inside_joint_limits(q_next):
        return False
    for k in range(substeps + 1):
        t = 0.0 if substeps == 0 else k / substeps
        qk = q + t * delta
        if not check_full_body_safety(qk, workspace).safe:
            return False
    return True


def safety_filter(
    q: Sequence[float],
    q_dot_nom: Sequence[float],
    workspace: Workspace,
    dt: float,
    vmax: float = MAX_JOINT_VELOCITY,
    substeps: int = N_FILTER_SUBSTEPS,
    tol: float = SCALE_TOLERANCE,
) -> FilterResult:
    """Return the safest velocity close to ``q_dot_nom`` (fail-safe).

    Always returns a finite FilterResult; never raises for normal numeric
    inputs. Any internal error collapses to a zero-velocity stop.
    """
    try:
        q = np.asarray(q, dtype=float).reshape(-1)
        q_dot_nom = np.asarray(q_dot_nom, dtype=float).reshape(-1)
        if q.shape[0] != N_JOINTS or q_dot_nom.shape[0] != N_JOINTS:
            return _stop("invalid command shape")
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(q_dot_nom))):
            return _stop("non-finite input")
        if dt <= 0:
            return _stop("non-positive dt")

        # Already nominally zero -> nothing to do, but still finite & safe-ish.
        if not np.any(np.abs(q_dot_nom) > 0.0):
            return FilterResult(_ZERO.copy(), 0.0, True, False, "nominal velocity zero")

        # Full nominal speed viable?
        if _candidate_feasible(q, q_dot_nom, dt, 1.0, workspace, substeps):
            return FilterResult(
                np.clip(q_dot_nom, -vmax, vmax), 1.0, False, False, "nominal action safe"
            )

        # If we cannot even stand still safely, we are already in a bad state:
        # the only honest command is zero velocity (do not make it worse).
        if not _candidate_feasible(q, q_dot_nom, dt, 0.0, workspace, substeps):
            return _stop("current state unsafe; cannot guarantee any motion")

        # Binary search the largest safe scale in (0, 1).
        lo, hi = 0.0, 1.0
        iters = max(1, int(np.ceil(np.log2(1.0 / tol))) + 1)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if _candidate_feasible(q, q_dot_nom, dt, mid, workspace, substeps):
                lo = mid
            else:
                hi = mid
        scale = lo
        q_dot_safe = np.clip(scale * q_dot_nom, -vmax, vmax)
        if np.all(np.abs(q_dot_safe) <= 0.0):
            return FilterResult(_ZERO.copy(), 0.0, True, True, "scaled to zero (stop)")
        return FilterResult(q_dot_safe, float(scale), False, True,
                            f"scaled to {scale:.3f} of nominal")
    except Exception as exc:  # fail-safe: never let the filter crash the robot
        return _stop(f"filter exception: {type(exc).__name__}")


def _stop(reason: str) -> FilterResult:
    return FilterResult(_ZERO.copy(), 0.0, True, True, reason)
