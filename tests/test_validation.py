"""输入校验(对应必测场景 §10.5 invalid_input,评分项: 输入与 50 点轨迹处理, 10 分)。

VLA 输出无安全保证,可能出现 NaN/Inf/形状错/点数错/越界/突跳。校验的硬要求
(验收 §3):"非法输入不得进入 Mock Robot"。本文件逐项构造畸形输入,确认被拒绝且
零步执行(executed_steps==0,机器人从未被创建/步进)。

通过意味着:任何脏数据在入口就被挡住,不会毒化执行轨迹。
"""
import numpy as np
import pytest

from safe_motion.config import ACTION_POINTS, DEFAULT_ACTION_HZ, N_JOINTS
from safe_motion.replay import validate_input, run_scenario


GOOD_JS = [0.0, -1.2, 1.4, -1.0, -1.5, 0.0]


def _good_chunk():
    """合法的 50×6 轨迹(基于 GOOD_JS 的微小渐进)。"""
    q0 = np.array(GOOD_JS)
    return [list(q0 + 0.01 * (i + 1) / 50) for i in range(ACTION_POINTS)]


def _payload(**over):
    """构造一个合法 payload,再用关键字参数注入畸形字段。"""
    p = {"action_hz": DEFAULT_ACTION_HZ, "joint_state": GOOD_JS,
         "action_chunk": _good_chunk(), "workspace": None}
    p.update(over)
    return p


def test_valid_payload_passs():
    """基线:完全合法的 payload 必须通过校验,且解析出正确 shape。"""
    ok, errs, parsed = validate_input(_payload())
    assert ok and not errs and parsed is not None
    assert parsed["action_chunk"].shape == (ACTION_POINTS, N_JOINTS)


def test_rejects_nan():
    """NaN 目标 → 拒绝(错误信息含 'NaN')。"""
    p = _payload()
    p["action_chunk"][10][2] = float("nan")
    ok, errs, _ = validate_input(p)
    assert not ok and any("NaN" in e for e in errs)


def test_rejects_inf():
    """Inf 目标 → 拒绝。"""
    p = _payload()
    p["action_chunk"][0][0] = float("inf")
    ok, errs, _ = validate_input(p)
    assert not ok and any("Inf" in e for e in errs)


def test_rejects_wrong_shape_too_few_points():
    """轨迹不足 50 点(只有 10 点) → 拒绝。"""
    p = _payload(action_chunk=[GOOD_JS] * 10)  # only 10 points
    ok, errs, _ = validate_input(p)
    assert not ok and any("shape" in e for e in errs)


def test_rejects_wrong_joints_per_point():
    """每点关节数错(3 而非 6) → 拒绝。"""
    p = _payload(action_chunk=[[0, 0, 0]] * ACTION_POINTS)  # 3 joints
    ok, errs, _ = validate_input(p)
    assert not ok and any("shape" in e for e in errs)


def test_rejects_non_positive_action_hz():
    """action_hz≤0 → 拒绝(会导致 dt 无意义)。"""
    ok, errs, _ = validate_input(_payload(action_hz=0.0))
    assert not ok and any("action_hz" in e for e in errs)


def test_rejects_out_of_range_joint_state():
    """joint_state 超关节范围 → 拒绝。"""
    p = _payload(joint_state=[100.0, 0, 0, 0, 0, 0])
    ok, errs, _ = validate_input(p)
    assert not ok and any("joint_state" in e for e in errs)


def test_rejects_out_of_range_target():
    """目标超关节范围 → 拒绝。"""
    p = _payload()
    p["action_chunk"][5][1] = 50.0  # beyond +2*pi
    ok, errs, _ = validate_input(p)
    assert not ok and any("joint position" in e for e in errs)


def test_rejects_large_jump():
    """首点与当前状态间突跳超阈值 → 拒绝(防 VLA 突跳)。"""
    p = _payload()
    p["action_chunk"][0] = [v + 5.0 for v in GOOD_JS]  # huge first jump
    ok, errs, _ = validate_input(p)
    assert not ok and any("jump" in e for e in errs)


def test_invalid_input_never_touches_robot():
    """【硬要求】非法 payload → executed_steps==0(机器人零步执行)。

    预期:即便含 NaN,run_scenario 也直接返回 input_valid=False,从不创建 MockRobot。
    """
    p = _payload()
    p["action_chunk"][0][0] = float("nan")
    res = run_scenario(p)
    assert not res.input_valid
    assert res.executed_steps == 0
