"""Workspace geometry and full-body safety checking.

The workstation is modelled as a single rectangular keep-in box. A robot
configuration is "full-body safe" iff every point on the arm skeleton (the FK
points plus samples along each link) lies inside the box with a non-negative
margin.

Design choice (方案 A in the brief): link sampling. Each straight link segment
between consecutive FK points is sampled at a fixed spacing (default 2 cm). We
also expose the analytic segment-margin helper so a caller can opt for the
exact 方案 B check. See the README for the spacing rationale and error analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from .config import (
    DEFAULT_WORKSPACE,
    KINEMATIC_POINT_NAMES,
    LINK_SAMPLE_SPACING_M,
    SAFETY_MARGIN_M,
)
from .kinematics import forward_kinematics

# Boundary labels for diagnostics. Order MUST match the margin column layout
# used in point_margin / check_full_body_safety, which concatenates the three
# lower-face distances then the three upper-face distances:
#   [x-xmin, y-ymin, z-zmin, xmax-x, ymax-y, zmax-z].
BOUNDARY_NAMES = ("x_min", "y_min", "z_min", "x_max", "y_max", "z_max")


@dataclass(frozen=True)
class Workspace:
    """Rectangular keep-in box [x,y,z] each as (low, high)."""

    x: Tuple[float, float]
    y: Tuple[float, float]
    z: Tuple[float, float]
    # Extra inset kept clear on every face (m).
    margin: float = SAFETY_MARGIN_M

    @classmethod
    def from_dict(cls, d: Optional[Dict] = None, margin: float = SAFETY_MARGIN_M) -> "Workspace":
        d = dict(d) if d else dict(DEFAULT_WORKSPACE)
        return cls(x=tuple(d["x"]), y=tuple(d["y"]), z=tuple(d["z"]), margin=margin)

    def to_dict(self) -> Dict[str, Tuple[float, float]]:
        return {"x": self.x, "y": self.y, "z": self.z}

    @property
    def lows(self) -> np.ndarray:
        return np.array([self.x[0], self.y[0], self.z[0]]) + self.margin

    @property
    def highs(self) -> np.ndarray:
        return np.array([self.x[1], self.y[1], self.z[1]]) - self.margin

    def contains(self, p: Sequence[float]) -> bool:
        """True iff point p is strictly inside the (margin-inset) box."""
        p = np.asarray(p, dtype=float)
        return bool(np.all(p >= self.lows) and np.all(p <= self.highs))

    def point_margin(self, p: Sequence[float]) -> Tuple[float, str]:
        """Signed distance of p to the nearest (margin-inset) face.

        Returns (margin, boundary). margin >= 0 means inside. The boundary is
        the name of the offending/nearest face.
        """
        p = np.asarray(p, dtype=float)
        lows, highs = self.lows, self.highs
        dists = np.concatenate([p - lows, highs - p])  # to [xmin,ymin,zmin, x,y,z max]
        idx = int(np.argmin(dists))
        return float(dists[idx]), BOUNDARY_NAMES[idx]


def _sample_link(a: np.ndarray, b: np.ndarray, spacing: float) -> np.ndarray:
    """Sample points along segment a->b (endpoints excluded) at ~`spacing`."""
    length = float(np.linalg.norm(b - a))
    if length <= 0 or spacing <= 0:
        return np.empty((0, 3))
    n = max(1, int(np.ceil(length / spacing)) - 1)
    ts = np.linspace(0.0, 1.0, n + 2)[1:-1]  # interior samples only
    return a[None, :] + ts[:, None] * (b - a)[None, :]


def arm_sample_points(
    q: Sequence[float],
    spacing: float = LINK_SAMPLE_SPACING_M,
    skip_base: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (points, sources, skeleton) for the arm at configuration q.

    ``points`` stacks the checkable skeleton points followed by interior
    samples on every checkable link. ``sources[i]`` is the *absolute* FK
    skeleton index that row i belongs to (skeleton points map to themselves;
    samples on the link between skeleton j and j+1 are labelled j). ``skeleton``
    is the full (7,3) FK skeleton for convenience.

    The fixed base (index 0) and the base->shoulder pedestal link are excluded
    by default: the base is the floor-mounted pillar that sits below the table
    (z_min) by design and does not move with the joints. The checkable arm body
    therefore runs from joint_1 (shoulder) to tcp. This matches the reference
    implementation (its source min margin == shoulder clearance, not the base).
    """
    fk = forward_kinematics(q)
    skel = fk["points"]  # (P,3), P == len(KINEMATIC_POINT_NAMES) == 7
    start = 1 if skip_base else 0
    checkable = skel[start:]
    pts = [checkable]
    src = [np.arange(start, skel.shape[0])]
    for i in range(start, skel.shape[0] - 1):
        samples = _sample_link(skel[i], skel[i + 1], spacing)
        pts.append(samples)
        src.append(np.full(samples.shape[0], i, dtype=int))
    points = np.vstack(pts)
    sources = np.concatenate(src)
    return points, sources, skel


@dataclass
class SafetyReport:
    """Result of a full-body safety check for one configuration."""

    safe: bool
    min_margin: float
    worst_boundary: str
    worst_position: np.ndarray              # 3D point with the smallest margin
    worst_skeleton_index: int               # index into KINEMATIC_POINT_NAMES
    worst_point_name: str                   # name of that skeleton point
    tcp_margin: float
    tcp_position: np.ndarray
    n_checked_points: int
    margins: np.ndarray = field(repr=False)  # per-checked-point margins

    def as_dict(self) -> Dict:
        return {
            "safe": bool(self.safe),
            "min_margin": float(self.min_margin),
            "worst_boundary": self.worst_boundary,
            "worst_position": [float(v) for v in self.worst_position],
            "worst_skeleton_index": int(self.worst_skeleton_index),
            "worst_point_name": self.worst_point_name,
            "tcp_margin": float(self.tcp_margin),
            "tcp_position": [float(v) for v in self.tcp_position],
            "n_checked_points": int(self.n_checked_points),
        }


def check_full_body_safety(
    q: Sequence[float],
    workspace: Workspace,
    spacing: float = LINK_SAMPLE_SPACING_M,
) -> SafetyReport:
    """Check the entire arm (skeleton + link samples) against ``workspace``.

    A configuration is safe iff ``min_margin >= 0``. Crucially this examines
    every link, so a TCP that sits safely inside while an intermediate link
    pokes through a face is still flagged unsafe (see real_03).
    """
    points, sources, skel = arm_sample_points(q, spacing, skip_base=True)
    lows, highs = workspace.lows, workspace.highs
    dists = np.concatenate([points - lows[None, :], highs[None, :] - points], axis=1)
    margins = dists.min(axis=1)
    worst_local = int(np.argmin(margins))
    min_margin = float(margins[worst_local])
    worst_pos = points[worst_local]
    boundary = BOUNDARY_NAMES[int(np.argmin(dists[worst_local]))]

    skel_idx = int(sources[worst_local])
    tcp_pos = skel[-1]
    tcp_margin = float(workspace.point_margin(tcp_pos)[0])

    return SafetyReport(
        safe=min_margin >= 0.0,
        min_margin=min_margin,
        worst_boundary=boundary,
        worst_position=worst_pos,
        worst_skeleton_index=skel_idx,
        worst_point_name=KINEMATIC_POINT_NAMES[skel_idx] if skel_idx < len(KINEMATIC_POINT_NAMES) else f"link@{skel_idx}",
        tcp_margin=tcp_margin,
        tcp_position=tcp_pos,
        n_checked_points=int(points.shape[0]),
        margins=margins,
    )


def segment_min_margin(
    a: Sequence[float], b: Sequence[float], workspace: Workspace
) -> float:
    """Analytic min margin of a whole segment a->b (方案 B helper).

    The margin of a point along the segment is the min over the 6 faces; the
    minimum over the segment occurs at an endpoint for each linear face term,
    so the segment min margin == min of the endpoint margins is NOT generally
    true (the min-over-faces is concave, segment min is at an endpoint of each
    piece). We evaluate exactly by clipping the segment to each face's slab.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    # The signed distance to each face is affine in t; its min over t in [0,1]
    # is at an endpoint. The point margin = min over the 6 affine functions.
    # min over t of (min over faces) = min over faces of (min over t) because
    # min commutes. So checking the two endpoints analytically gives the exact
    # segment min margin.
    return min(workspace.point_margin(a)[0], workspace.point_margin(b)[0])


def is_state_full_body_safe(
    q: Sequence[float], workspace: Workspace, spacing: float = LINK_SAMPLE_SPACING_M
) -> bool:
    """Boolean convenience wrapper around check_full_body_safety."""
    return check_full_body_safety(q, workspace, spacing).safe
