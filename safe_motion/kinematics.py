"""UR5 nominal forward kinematics (standard DH convention).

For each link i we apply the standard-DH transform

    T_i = Rotz(theta_i) * Transl_z(d_i) * Transl_x(a_i) * Rotx(alpha_i)

with theta_i = q_i. The cumulative transforms T_0^1 ... T_0^6 give the joint
frame origins; together with the base origin these are the kinematic points
that define the arm's skeleton (base -> joint_1 -> ... -> joint_6 -> tcp).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import ALPHA, A, D, KINEMATIC_POINT_NAMES, N_JOINTS


def _dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Single standard-DH homogeneous transform (4x4)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def forward_kinematics(q: Sequence[float]) -> Dict[str, object]:
    """Compute UR5 forward kinematics for joint vector ``q`` (6 values, rad).

    Returns a dict with:
        ``points`` : (8, 3) ndarray, rows are base, joint_1..joint_6, tcp.
        ``names``  : tuple of point names aligned with ``points`` rows.
        ``T``      : (4, 4) ndarray, base->tcp homogeneous transform.
        ``frames`` : list of (4, 4) cumulative transforms per point
                     (base = identity, then T_0^1 .. T_0^6 for joint_1..tcp).
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape[0] != N_JOINTS:
        raise ValueError(f"q must have {N_JOINTS} joints, got {q.shape[0]}")

    T_cum = np.eye(4)
    frames: List[np.ndarray] = [T_cum.copy()]  # base frame
    points: List[np.ndarray] = [np.zeros(3)]

    for i in range(N_JOINTS):
        T_i = _dh_transform(q[i], D[i], A[i], ALPHA[i])
        T_cum = T_cum @ T_i
        frames.append(T_cum.copy())
        points.append(T_cum[:3, 3].copy())

    return {
        "points": np.array(points, dtype=float),
        "names": KINEMATIC_POINT_NAMES,
        "T": T_cum.copy(),
        "frames": frames,
    }


def fk_points(q: Sequence[float]) -> np.ndarray:
    """Convenience: return just the (8, 3) skeleton points for ``q``."""
    return forward_kinematics(q)["points"]


def tcp_position(q: Sequence[float]) -> np.ndarray:
    """Convenience: return the 3D TCP position for ``q``."""
    return fk_points(q)[-1]
