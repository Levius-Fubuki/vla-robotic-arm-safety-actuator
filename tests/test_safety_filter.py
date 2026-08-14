"""安全过滤算法(评分项: 安全过滤算法, 25 分 —— 算法单项最高)。

过滤器要做三件事(验收 §7):
  · 安全则尽量保持原动作(scale=1);
  · 不安全则缩放方向、降低幅度(scale<1);
  · 无法安全移动则停止(scale=0)。

硬要求(验收"原则上不通过"条款之一):
  "Safety Filter 失败后继续执行原始动作" 直接判不通过。
  所以本文件反复测 fail-safe:任何异常/非有限/形状错 → 必须输出零速度。

通过意味着:filter 既能贴边保持动作,又在一切异常下停机,绝不放行原始 VLA 动作。
"""
import numpy as np
import pytest

from safe_motion.config import DEFAULT_WORKSPACE, MAX_JOINT_VELOCITY
from safe_motion.geometry import Workspace, check_full_body_safety
from safe_motion.safety_filter import (
    FilterResult,
    nominal_control,
    safety_filter,
    inside_joint_limits,
)


def test_nominal_control_clips_to_vmax():
    """名义速度生成:超大的关节目标差被截断到 ±vmax。

    预期:输出各分量幅度 ≤ MAX_JOINT_VELOCITY。防止 VLA 突跳生成超速指令。
    """
    q = np.zeros(6)
    q_target = np.array([10.0, 0, 0, 0, 0, 0])  # huge step -> huge velocity
    qd = nominal_control(q, q_target, dt=0.05, vmax=MAX_JOINT_VELOCITY)
    assert np.all(np.abs(qd) <= MAX_JOINT_VELOCITY + 1e-9)


def test_safe_nominal_action_is_passed_through(default_workspace):
    """安全动作应原样通过(scale=1,不被改写)——"尽量保持原动作"。

    预期:远离边界的微小运动,scale≈1,modified=False,stopped=False。
    """
    # tiny step away from any boundary -> full-scale, not modified
    q = np.array([0, -1.2, 1.4, -1.0, -1.5, 0.0])
    qd_nom = nominal_control(q, q + 1e-3, dt=0.05)
    res = safety_filter(q, qd_nom, default_workspace, dt=0.05)
    assert res.scale == pytest.approx(1.0)
    assert not res.modified
    assert not res.stopped


def test_filter_stops_when_motion_would_breach():
    """【关键】从 real_01 的"最后一个安全帧"出发,下一目标会穿 z_min。

    预期:filter 介入(scale<1 或 stop),且实际到达的下一状态仍判 safe。
    即"宁可缩放/停,也不让 q_next 越界"。这是过滤器的核心职责。
    """
    import json, os
    docs = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "docs")
    # resolve docs dir relative to this test file
    here = os.path.dirname(os.path.abspath(__file__))
    docs = os.path.normpath(os.path.join(here, "..", "..", "docs"))
    payload = json.load(open(os.path.join(docs, "real_01_lower_z_boundary.json")))
    ws = Workspace.from_dict(payload["workspace"])
    chunk = payload["action_chunk"]
    # find the first frame whose NEXT target is unsafe
    f = None
    for i in range(len(chunk) - 1):
        if check_full_body_safety(chunk[i], ws).safe and not check_full_body_safety(chunk[i + 1], ws).safe:
            f = i
            break
    assert f is not None
    q = np.asarray(chunk[f])           # 当前安全状态
    q_target = np.asarray(chunk[f + 1])  # 下一个(不安全)目标
    assert check_full_body_safety(q, ws).safe
    qd_nom = nominal_control(q, q_target, dt=0.05)
    res = safety_filter(q, qd_nom, ws, dt=0.05)
    q_next = q + res.q_dot * 0.05
    assert check_full_body_safety(q_next, ws).safe   # 实际到达的状态必须安全
    assert res.scale < 1.0 or res.stopped            # filter 必须介入


def test_fail_safe_on_exception(monkeypatch):
    """【Fail-safe 硬要求】filter 内部抛异常时,必须输出零速度,绝不放行原动作。

    预期:即便 check_full_body_safety 抛错,返回 q_dot 全零、stopped=True。
    对应验收 §16.5"人为制造 filter 异常 → 系统是否停止"。
    """
    ws = Workspace.from_dict(DEFAULT_WORKSPACE)
    q = np.array([0, -1.2, 1.4, -1.0, -1.5, 0.0])

    def boom(*a, **k):
        raise RuntimeError("simulated filter failure")
    monkeypatch.setattr("safe_motion.safety_filter.check_full_body_safety", boom)
    res = safety_filter(q, np.zeros(6) + 1e-3, ws, dt=0.05)
    assert res.stopped
    assert np.all(res.q_dot == 0.0)


def test_fail_safe_on_nonfinite_input(default_workspace):
    """【Fail-safe】输入含 NaN → 零速度。"""
    res = safety_filter([0, -1.2, 1.4, -1.0, -1.5, 0.0],
                        [np.nan, 0, 0, 0, 0, 0], default_workspace, dt=0.05)
    assert res.stopped and np.all(res.q_dot == 0.0)


def test_fail_safe_on_bad_shape(default_workspace):
    """【Fail-safe】输入维度不匹配 → 零速度。"""
    res = safety_filter([0, 0, 0], [0, 0, 0, 0, 0, 0], default_workspace, dt=0.05)
    assert res.stopped and np.all(res.q_dot == 0.0)


def test_filter_never_outputs_nonfinite(default_workspace):
    """【不变量 §13】任何对抗性输入下,输出速度都必须是有限数值。"""
    q = np.array([0, -1.2, 1.4, -1.0, -1.5, 0.0])
    for qd in ([1e9, -1e9, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]):
        res = safety_filter(q, np.asarray(qd, float), default_workspace, dt=0.05)
        assert np.all(np.isfinite(res.q_dot))


def test_inside_joint_limits():
    """关节限位判定:框内 True、框外 False。"""
    assert inside_joint_limits([0, 0, 0, 0, 0, 0])
    assert not inside_joint_limits([100, 0, 0, 0, 0, 0])
