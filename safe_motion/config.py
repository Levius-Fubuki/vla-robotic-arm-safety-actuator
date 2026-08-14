"""Central configuration: UR5 nominal DH parameters, joint limits, workspace,
and tunable safety parameters.

All units: radians for angles, metres for lengths, rad/s for velocities.
These are the *nominal* textbook values; they are NOT a calibrated real UR5.
"""

import math
from collections import OrderedDict
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# UR5 nominal DH parameters (standard DH convention).
# Source: UR5 user manual / ur_kinematics reference. See README for details.
# ---------------------------------------------------------------------------

A = [0.0, -0.425, -0.39225, 0.0, 0.0, 0.0]
D = [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]
ALPHA = [math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0]

# Packaged for kinematics.
UR5_DH: Dict[str, List[float]] = {"a": A, "d": D, "alpha": ALPHA}

# Names of the kinematic skeleton points returned by forward_kinematics, in
# order. With the standard-DH model the 6 cumulative frame origins give 7
# distinct points: base, joint_1..joint_5 (frame origins 1..5) and tcp (frame
# origin 6, i.e. d6 folded in). There is no distinct joint_6 point: frame 6's
# origin *is* the TCP. Verified to match the assignment's independent reference
# implementation to ~1e-17 m on docs/real_*.json.
KINEMATIC_POINT_NAMES: Tuple[str, ...] = (
    "base",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "tcp",
)

# ---------------------------------------------------------------------------
# Joint limits.
# UR5 catalog: +/-360 deg = +/-2*pi rad per joint. These bound the *commanded*
# targets; the MockRobot rejects any state outside them.
# ---------------------------------------------------------------------------

_JOINT_RANGE_RAD = 2.0 * math.pi  # +/- 360 deg
JOINT_LIMITS: "OrderedDict[str, Tuple[float, float]]" = OrderedDict(
    (name, (-_JOINT_RANGE_RAD, _JOINT_RANGE_RAD))
    for name in (f"joint_{i}" for i in range(1, 7))
)

# Lower / upper arrays for vectorised use.
JOINT_LIMITS_LOW = [v[0] for v in JOINT_LIMITS.values()]
JOINT_LIMITS_HIGH = [v[1] for v in JOINT_LIMITS.values()]

# Per-joint max angular velocity (rad/s). UR5 catalog: 3.14 rad/s (~180 deg/s).
MAX_JOINT_VELOCITY = 3.14

# ---------------------------------------------------------------------------
# Default keep-in workspace: rectangular box around the table (metres).
# ---------------------------------------------------------------------------

DEFAULT_WORKSPACE: Dict[str, Tuple[float, float]] = {
    "x": (-0.70, 0.70),
    "y": (-0.70, 0.70),
    "z": (0.05, 0.90),
}

# ---------------------------------------------------------------------------
# Trajectory contract.
# ---------------------------------------------------------------------------

ACTION_POINTS = 50          # action_chunk must contain exactly this many points
N_JOINTS = 6                # UR5 has six revolute joints
DEFAULT_ACTION_HZ = 20.0    # 20 Hz -> dt = 0.05 s

# ---------------------------------------------------------------------------
# Input-validation tunables.
# ---------------------------------------------------------------------------

# Max allowed joint jump between the current joint_state and the first target,
# and between consecutive targets (rad). A jump larger than this is treated as
# a VLA glitch. Set comfortably above the largest step seen in the real data
# (~0.039 rad/step) but below what is physically reachable at vmax*dt
# (3.14*0.05 = 0.157 rad). 0.5 rad is a generous glitch threshold.
MAX_JOINT_JUMP_RAD = 0.5

# ---------------------------------------------------------------------------
# Safety-filter tunables.
# ---------------------------------------------------------------------------

# Link-sampling spacing for the full-body check (m). 2 cm: see README for the
# rationale (max chord error vs. a true capsule).
LINK_SAMPLE_SPACING_M = 0.02

# Extra safety margin kept inside the workspace (m). The arm must stay at least
# this far from every face; >0 gives robustness against FK/model error. 0 means
# the nominal workspace boundary itself is the limit.
SAFETY_MARGIN_M = 0.0

# How many sub-steps to check along each candidate motion q -> q+qdot*dt.
# 1 = check only the endpoint. >=2 interpolates the swept motion (finer).
N_FILTER_SUBSTEPS = 2

# Velocity-scale candidates for the discrete fallback search (used if the
# binary search is disabled). The filter returns the largest safe scale.
VELOCITY_SCALE_GRID = (1.0, 0.75, 0.5, 0.25, 0.0)

# Binary-search resolution for the velocity scale.
SCALE_TOLERANCE = 1e-3
