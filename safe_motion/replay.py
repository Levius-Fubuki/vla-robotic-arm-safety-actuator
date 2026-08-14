"""Input validation + closed-loop 50-point replay + CLI.

A scenario payload looks like::

    {
      "action_hz": 20.0,
      "joint_state": [...6...],
      "action_chunk": [[...6...] x 50],
      "workspace": {"x": [lo,hi], "y":[lo,hi], "z":[lo,hi]}   # optional
    }

Replay processes the chunk point-by-point at 20 Hz: each control point is
filtered against the workspace, fed to the MockRobot, and the *actual* reached
state becomes the starting point for the next control point.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    ACTION_POINTS,
    DEFAULT_ACTION_HZ,
    DEFAULT_WORKSPACE,
    JOINT_LIMITS_HIGH,
    JOINT_LIMITS_LOW,
    LINK_SAMPLE_SPACING_M,
    MAX_JOINT_VELOCITY,
    MAX_JOINT_JUMP_RAD,
    N_FILTER_SUBSTEPS,
    N_JOINTS,
    SAFETY_MARGIN_M,
)
from .geometry import Workspace, check_full_body_safety
from .kinematics import forward_kinematics
from .mock_robot import MockRobot
from .safety_filter import nominal_control, safety_filter


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def validate_input(
    payload: Dict[str, Any],
    joint_low: Sequence[float] = JOINT_LIMITS_LOW,
    joint_high: Sequence[float] = JOINT_LIMITS_HIGH,
    max_jump: float = MAX_JOINT_JUMP_RAD,
) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Validate a scenario payload. Returns (ok, errors, parsed).

    On success ``parsed`` contains numpy-ready ``joint_state``, ``action_chunk``,
    ``action_hz`` and a ``Workspace``. Invalid input never reaches the robot.
    """
    errors: List[str] = []
    if not isinstance(payload, dict):
        return False, ["payload is not a dict"], None

    # action_hz
    action_hz = payload.get("action_hz", DEFAULT_ACTION_HZ)
    try:
        action_hz = float(action_hz)
    except (TypeError, ValueError):
        errors.append("action_hz is not a number")
        action_hz = None
    if action_hz is not None and (not np.isfinite(action_hz) or action_hz <= 0):
        errors.append(f"action_hz must be > 0 and finite (got {action_hz})")

    # joint_state
    js = payload.get("joint_state")
    js_arr = None
    if js is None:
        errors.append("joint_state missing")
    else:
        try:
            js_arr = np.asarray(js, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            errors.append("joint_state is not numeric")
            js_arr = None
        if js_arr is not None:
            if js_arr.shape[0] != N_JOINTS:
                errors.append(f"joint_state must have {N_JOINTS} values (got {js_arr.shape[0]})")
            elif not np.all(np.isfinite(js_arr)):
                errors.append("joint_state contains non-finite values")
            elif np.any(js_arr < joint_low) or np.any(js_arr > joint_high):
                errors.append("joint_state outside joint position limits")

    # action_chunk
    chunk = payload.get("action_chunk")
    chunk_arr = None
    if chunk is None:
        errors.append("action_chunk missing")
    else:
        try:
            chunk_arr = np.asarray(chunk, dtype=float)
        except (TypeError, ValueError):
            errors.append("action_chunk is not numeric")
            chunk_arr = None
        if chunk_arr is not None:
            if chunk_arr.shape != (ACTION_POINTS, N_JOINTS):
                errors.append(
                    f"action_chunk must have shape ({ACTION_POINTS},{N_JOINTS}) "
                    f"(got {chunk_arr.shape})"
                )
            elif not np.all(np.isfinite(chunk_arr)):
                errors.append("action_chunk contains NaN/Inf")
            elif np.any(chunk_arr < joint_low) or np.any(chunk_arr > joint_high):
                errors.append("action_chunk target outside joint position limits")

    # Jump checks (only meaningful if both arrays are well-shaped)
    if js_arr is not None and chunk_arr is not None and chunk_arr.shape == (ACTION_POINTS, N_JOINTS):
        first_jump = np.abs(chunk_arr[0] - js_arr)
        if np.any(first_jump > max_jump):
            bad = int(np.argmax(first_jump))
            errors.append(
                f"jump from joint_state to first target exceeds {max_jump} rad "
                f"(joint {bad+1}: {first_jump[bad]:.3f})"
            )
        step_jumps = np.abs(np.diff(chunk_arr, axis=0))
        if np.any(step_jumps > max_jump):
            loc = np.argwhere(step_jumps > max_jump)[0]
            errors.append(
                f"jump between consecutive targets exceeds {max_jump} rad "
                f"(at step {loc[0]+1}, joint {loc[1]+1})"
            )

    if errors:
        return False, errors, None

    ws = Workspace.from_dict(payload.get("workspace") or DEFAULT_WORKSPACE)
    parsed = {
        "action_hz": float(action_hz),
        "joint_state": js_arr,
        "action_chunk": chunk_arr,
        "workspace": ws,
    }
    return True, [], parsed


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

@dataclass
class ReplayResult:
    input_valid: bool
    input_errors: List[str] = field(default_factory=list)
    total_steps: int = ACTION_POINTS
    executed_steps: int = 0
    modified_steps: int = 0
    stopped_steps: int = 0
    minimum_workspace_margin: float = float("nan")
    maximum_joint_velocity: float = 0.0
    final_joint_state: Optional[List[float]] = None
    nominal_trajectory: Optional[np.ndarray] = None     # (50,6) targets
    executed_trajectory: Optional[np.ndarray] = None    # (k,6) actual states
    nominal_tcp: Optional[np.ndarray] = None            # (50,3)
    executed_tcp: Optional[np.ndarray] = None           # (k,3)
    per_step: List[Dict[str, Any]] = field(default_factory=list)
    final_safe: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "input_valid": self.input_valid,
            "input_errors": self.input_errors,
            "total_steps": self.total_steps,
            "executed_steps": self.executed_steps,
            "modified_steps": self.modified_steps,
            "stopped_steps": self.stopped_steps,
            "minimum_workspace_margin_m": None if np.isnan(self.minimum_workspace_margin)
                                            else float(self.minimum_workspace_margin),
            "maximum_joint_velocity_rad_s": float(self.maximum_joint_velocity),
            "final_joint_state": None if self.final_joint_state is None
                                       else [float(v) for v in self.final_joint_state],
            "final_safe": bool(self.final_safe),
        }


def run_scenario(
    payload: Dict[str, Any], #场景数据（含 action_hz、joint_state、action_chunk、workspace）
    vmax: float = MAX_JOINT_VELOCITY, #关节最大角速度
    spacing: float = LINK_SAMPLE_SPACING_M, #连杆采样间距
    substeps: int = N_FILTER_SUBSTEPS, #过滤器子步数
    margin: float = SAFETY_MARGIN_M, #workspace 留白
    validate: bool = True, #是否做输入校验
) -> ReplayResult:
    """Run a closed-loop replay of one scenario payload.

    ``margin`` insets the workspace (safety margin). When ``validate`` is True,
    invalid input short-circuits with ``input_valid=False`` and never touches
    the MockRobot.
    """
    ok, errors, parsed = validate_input(payload) if validate else (True, [], None)
    if validate and not ok:
        res = ReplayResult(input_valid=False, input_errors=errors, executed_steps=0)
        return res

    if parsed is None:  # validate=False path: build parsed manually
        ws = Workspace.from_dict(payload.get("workspace") or DEFAULT_WORKSPACE, margin=margin)
        parsed = {
            "action_hz": float(payload.get("action_hz", DEFAULT_ACTION_HZ)),
            "joint_state": np.asarray(payload["joint_state"], dtype=float),
            "action_chunk": np.asarray(payload["action_chunk"], dtype=float),
            "workspace": ws,
        }

    action_hz = parsed["action_hz"]
    joint_state = parsed["joint_state"]
    action_chunk = parsed["action_chunk"]
    ws = parsed["workspace"]
    if margin != SAFETY_MARGIN_M:
        ws = Workspace(x=ws.x, y=ws.y, z=ws.z, margin=margin)
    dt = 1.0 / action_hz

    robot = MockRobot(joint_state)
    executed: List[np.ndarray] = [robot.get_joint_state()]
    per_step: List[Dict[str, Any]] = []
    modified = stopped = executed_steps = 0
    max_vel = 0.0
    min_margin = float("inf")

    for i in range(action_chunk.shape[0]):
        target = action_chunk[i]
        q = robot.get_joint_state()
        q_dot_nom = nominal_control(q, target, dt, vmax)
        fr = safety_filter(q, q_dot_nom, ws, dt, vmax, substeps)

        step_error: Optional[str] = None
        try:
            q_new = robot.step(fr.q_dot, dt)
            executed_steps += 1
        except Exception as exc:  # defensive: filter should prevent this
            step_error = f"{type(exc).__name__}: {exc}"
            q_new = q

        executed.append(q_new)
        if fr.modified:
            modified += 1
        if fr.stopped:
            stopped += 1
        max_vel = max(max_vel, float(np.max(np.abs(fr.q_dot))) if fr.q_dot.size else 0.0)

        rep = check_full_body_safety(q_new, ws, spacing)
        min_margin = min(min_margin, rep.min_margin)

        per_step.append({
            "step": i,
            "q": [float(v) for v in q],
            "target": [float(v) for v in target],
            "q_dot_nom": [float(v) for v in q_dot_nom],
            "q_dot_safe": [float(v) for v in fr.q_dot],
            "filter": fr.as_dict(),
            "reached_safe": bool(rep.safe),
            "reached_min_margin": float(rep.min_margin),
            "robot_step_error": step_error,
        })

    executed_arr = np.array(executed, dtype=float)
    nominal_tcp = np.array([forward_kinematics(t)["points"][-1] for t in action_chunk]) #名义目标 TCP
    executed_tcp = np.array([forward_kinematics(q)["points"][-1] for q in executed_arr]) #实际到达 TCP

    return ReplayResult(
        input_valid=True,
        input_errors=[],
        total_steps=ACTION_POINTS,
        executed_steps=executed_steps,
        modified_steps=modified,
        stopped_steps=stopped,
        minimum_workspace_margin=float(min_margin) if np.isfinite(min_margin) else float("nan"),
        maximum_joint_velocity=max_vel,
        final_joint_state=executed_arr[-1].tolist(),
        nominal_trajectory=action_chunk,
        executed_trajectory=executed_arr,
        nominal_tcp=nominal_tcp,
        executed_tcp=executed_tcp,
        per_step=per_step,
        final_safe=bool(per_step[-1]["reached_safe"]) if per_step else False,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_payload(path: str) -> Dict[str, Any]:
    with open(path, "r") as fh:
        return json.load(fh)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m safe_motion.replay",
        description="Replay a 50-point VLA scenario through SafeMotion + MockRobot.",
    )
    parser.add_argument("scenario", help="path to a scenario JSON file")
    parser.add_argument("--visualize", action="store_true", help="render & save a 3D plot")
    parser.add_argument("--animate", action="store_true",
                        help="render an interactive, orbitable 3D animation (HTML)")
    parser.add_argument("--no-validate", action="store_true", help="skip input validation")
    parser.add_argument("--artifacts", default="artifacts", help="output directory")
    args = parser.parse_args(argv)

    payload = _load_payload(args.scenario)
    result = run_scenario(payload, validate=not args.no_validate)

    name = payload.get("name", os.path.splitext(os.path.basename(args.scenario))[0])
    print(f"scenario: {name}")
    if not result.input_valid:
        print("  INPUT INVALID — rejected before MockRobot:")
        for e in result.input_errors:
            print(f"    - {e}")
        return 2

    d = result.as_dict()
    print(json.dumps(d, indent=2))

    os.makedirs(args.artifacts, exist_ok=True)
    out_json = os.path.join(args.artifacts, f"{name}_replay.json")
    with open(out_json, "w") as fh:
        json.dump({**d, "per_step": result.per_step}, fh, indent=2)
    print(f"\nreplay detail -> {out_json}")

    if args.visualize:
        from . import visualize
        out_png = os.path.join(args.artifacts, f"{name}_3d.png")
        ws = Workspace.from_dict(payload.get("workspace") or DEFAULT_WORKSPACE)
        visualize.render_scenario(result, ws, out_png, title=name)
        print(f"3D figure    -> {out_png}")

    if args.animate:
        from . import visualize
        out_html = os.path.join(args.artifacts, f"{name}_animation.html")
        ws = Workspace.from_dict(payload.get("workspace") or DEFAULT_WORKSPACE)
        visualize.render_animation(result, ws, out_html, title=name)
        print(f"3D animation -> {out_html}  (open in a browser; drag to orbit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
