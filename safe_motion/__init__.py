"""VLA Robotic Arm Safety Actuator.

A pure-software safety layer (`SafeMotion`) that filters a 50-point VLA joint
trajectory for a UR5 arm against a rectangular keep-in workspace, using only a
nominal kinematic model and a deterministic MockRobot.

Public entry points:
    from safe_motion.kinematics import forward_kinematics
    from safe_motion.geometry import check_full_body_safety, Workspace
    from safe_motion.safety_filter import nominal_control, safety_filter
    from safe_motion.mock_robot import MockRobot
    from safe_motion.replay import run_scenario
"""

from .config import UR5_DH, DEFAULT_WORKSPACE, JOINT_LIMITS, MAX_JOINT_VELOCITY

__all__ = [
    "UR5_DH",
    "DEFAULT_WORKSPACE",
    "JOINT_LIMITS",
    "MAX_JOINT_VELOCITY",
]
