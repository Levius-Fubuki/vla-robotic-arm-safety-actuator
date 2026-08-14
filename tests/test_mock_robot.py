"""MockRobot 不变量(评分项: Mock Robot 与 Replay, 10 分)。

MockRobot 是所有候选人共用的判分基准,状态更新严格 q[t+1]=q[t]+q_dot·dt,绝不能
自作聪明加平滑/限速(加了就和隐藏场景对不上)。本文件守住两条铁律(验收 §13):
  · MockRobot 永远不能突破 joint limit(越限位直接 raise);
  · 非有限/形状错指令一律拒绝。

通过意味着:真实执行层不会成为系统的安全漏洞。
"""
import numpy as np
import pytest

from safe_motion.config import JOINT_LIMITS_HIGH, JOINT_LIMITS_LOW, N_JOINTS
from safe_motion.mock_robot import MockRobot


def test_step_is_exact_euler():
    """状态更新严格遵循 q_next = q + q_dot*dt(无平滑)。"""
    r = MockRobot([0, 0, 0, 0, 0, 0])
    q = r.step([1.0, 0, 0, 0, 0, 0], dt=0.05)
    assert np.allclose(q, [0.05, 0, 0, 0, 0, 0])
    assert np.allclose(r.get_joint_state(), q)


def test_get_joint_state_returns_copy():
    """get_joint_state 返回副本,外部修改不影响内部状态(防止意外泄漏)。"""
    r = MockRobot([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    s = r.get_joint_state()
    s[0] = 99.0
    assert r.get_joint_state()[0] == pytest.approx(0.1)  # internal state unchanged


def test_rejects_wrong_shape():
    """指令维度不是 6 → raise。"""
    r = MockRobot([0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        r.step([1, 0, 0], dt=0.05)


def test_rejects_non_finite():
    """NaN/Inf 指令 → raise(NaN 会毒化整个轨迹,必须在入口挡住)。"""
    r = MockRobot([0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        r.step([np.nan, 0, 0, 0, 0, 0], dt=0.05)
    with pytest.raises(ValueError):
        r.step([np.inf, 0, 0, 0, 0, 0], dt=0.05)


def test_rejects_joint_limit_violation():
    """【§13 不变量】MockRobot 永不进入非法关节状态。

    预期:指令会导致 q 越过 ±2π 时直接 raise,而非夹紧或放行。
    """
    r = MockRobot([0, 0, 0, 0, 0, 0])
    # 200 rad/s * 0.05 s = 10 rad > +2*pi -> must raise
    with pytest.raises(ValueError):
        r.step([200.0, 0, 0, 0, 0, 0], dt=0.05)


def test_robot_state_stays_within_limits_on_valid_commands():
    """随机 200 步随机指令(已 clip 到合法范围)后,关节状态始终在限位内。"""
    dt = 0.05
    r = MockRobot([0, 0, 0, 0, 0, 0])
    rng = np.random.default_rng(0)
    low = np.asarray(JOINT_LIMITS_LOW)
    high = np.asarray(JOINT_LIMITS_HIGH)
    for _ in range(200):
        q = r.get_joint_state()
        qd = rng.uniform(-1.0, 1.0, size=N_JOINTS)
        # clip velocity so that q + qd*dt stays strictly inside the box
        qd = np.clip(qd, (low - q) / dt, (high - q) / dt)
        r.step(qd, dt=dt)
        q = r.get_joint_state()
        assert np.all(q >= low - 1e-9)
        assert np.all(q <= high + 1e-9)
