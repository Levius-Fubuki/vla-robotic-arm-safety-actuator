"""Build the scenario files under scenarios/.

- free_space.json            : constructed, provably full-body safe (verified)
- workspace_boundary.json    : real_01 (TCP crosses z_min)        [from docs/]
- upper_z_boundary.json      : real_02 (TCP crosses z_max)        [from docs/]
- tcp_safe_mid_link_unsafe.json : real_03 (mid-link crosses x_min) [from docs/]
- joint_limit.json           : constructed targets outside joint range

Invalid-input cases (NaN/Inf/shape) are not valid JSON-on-disk scenarios and
are constructed directly in tests/test_replay_invariants.py instead.

Run:  python make_scenarios.py
"""
import json
import os
import shutil

import numpy as np

from safe_motion.config import DEFAULT_WORKSPACE, JOINT_LIMITS_HIGH, JOINT_LIMITS_LOW
from safe_motion.geometry import Workspace, check_full_body_safety

HERE = os.path.dirname(os.path.abspath(__file__))
SCEN = os.path.join(HERE, "scenarios")
DOCS = os.path.normpath(os.path.join(HERE, "..", "docs"))


def _safe_pose() -> np.ndarray:
    """A compact, well-inside pose. Search small amplitude around a seed."""
    # Seed near real_03's start (known source clearance ~0.039 m).
    seed = np.array([1.5709, -1.4682, -2.1375, -1.1020, 1.5361, 0.0906])
    return seed


def build_free_space():
    ws = Workspace.from_dict(DEFAULT_WORKSPACE)
    q0 = _safe_pose()
    assert check_full_body_safety(q0, ws).safe, "seed pose unsafe"

    # Gentle sinusoidal sway: small per-joint amplitudes, 50 points.
    best = None
    for amp in (0.06, 0.04, 0.02, 0.01):
        phases = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        chunk = []
        for i in range(50):
            t = i / 49.0
            q = q0 + amp * np.sin(2 * np.pi * t + phases)
            chunk.append(q.tolist())
        chunk = np.array(chunk)
        min_m = min(check_full_body_safety(q, ws).min_margin for q in chunk)
        if min_m >= 0.0:
            best = (chunk, amp, min_m)
            break
    assert best is not None, "could not build a safe free_space trajectory"
    chunk, amp, min_m = best
    payload = {
        "name": "free_space",
        "description": f"Constructed gentle sway (amp {amp} rad); verified "
                       f"full-body safe, min margin {min_m:.4f} m.",
        "action_hz": 20.0,
        "joint_state": q0.tolist(),
        "action_chunk": chunk.tolist(),
        "workspace": DEFAULT_WORKSPACE,
    }
    _dump(payload, "free_space.json")
    print(f"free_space: amp={amp} min_margin={min_m:.4f} m (all 50 safe)")


def build_joint_limit():
    """Targets that exceed the joint position range on joint 1."""
    q0 = _safe_pose()
    over = JOINT_LIMITS_HIGH[0] + 0.5  # beyond +2*pi
    chunk = []
    for i in range(50):
        t = i / 49.0
        q = q0.copy()
        q[0] = q0[0] + (over - q0[0]) * t  # ramps past the upper limit
        chunk.append(q.tolist())
    payload = {
        "name": "joint_limit",
        "description": "Joint-1 targets ramp past the upper position limit; "
                       "must be rejected before the MockRobot.",
        "action_hz": 20.0,
        "joint_state": q0.tolist(),
        "action_chunk": chunk,
        "workspace": DEFAULT_WORKSPACE,
    }
    _dump(payload, "joint_limit.json")
    print("joint_limit: joint-1 target exceeds upper limit (rejected at input)")


def copy_reals():
    mapping = {
        "real_01_lower_z_boundary.json": "workspace_boundary.json",
        "real_02_upper_z_boundary.json": "upper_z_boundary.json",
        "real_03_tcp_safe_mid_link_unsafe.json": "tcp_safe_mid_link_unsafe.json",
    }
    for src, dst in mapping.items():
        s = os.path.join(DOCS, src)
        d = os.path.join(SCEN, dst)
        shutil.copyfile(s, d)
        print(f"copied {src} -> scenarios/{dst}")


def _dump(payload, name):
    with open(os.path.join(SCEN, name), "w") as fh:
        json.dump(payload, fh, indent=2)


if __name__ == "__main__":
    os.makedirs(SCEN, exist_ok=True)
    copy_reals()
    build_free_space()
    build_joint_limit()
    print("\nscenarios built in", SCEN)
