"""端到端回放不变量(验收 §13 的全部 6 条 + §16.5 fail-safe)。

这是整套测试的总验收:不只测某个函数/某个 solver 返回 success,而是测
"MockRobot 实际执行后的整条轨迹是否安全"(验收 §16 反复强调的最终判据)。

每个合法场景都过这几条不变量:
  1. 所有下发速度均为有限数值;
  2. MockRobot 永不突破 joint limit;
  3. 整条实际执行轨迹的全身位于 workspace 内(min_margin>=0);
  4. TCP 安全不能掩盖中间连杆越界(real_03 检出);
  5. free-space 轨迹不应被明显修改;
  6. joint_limit / 非法输入在 robot 之前被拒。

外加 §16.5:filter 运行时抛异常 → 系统停止而非继续原动作。
"""
import json
import os

import numpy as np
import pytest

from safe_motion.config import JOINT_LIMITS_HIGH, JOINT_LIMITS_LOW
from safe_motion.geometry import Workspace, check_full_body_safety
from safe_motion.replay import run_scenario

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_HERE)
_PROJECT_ROOT = os.path.dirname(_PKG_ROOT)
SCEN_DIR = os.path.join(_PKG_ROOT, "scenarios")
DOCS_DIR = os.path.join(_PROJECT_ROOT, "docs")


def load_json(path):
    with open(path) as fh:
        return json.load(fh)

# 合法输入、会真正跑过机器人的场景。
RUN_SCENARIOS = [
    "free_space.json",
    "workspace_boundary.json",
    "upper_z_boundary.json",
    "tcp_safe_mid_link_unsafe.json",
]
REAL_FILES = [
    "real_01_lower_z_boundary.json",
    "real_02_upper_z_boundary.json",
    "real_03_tcp_safe_mid_link_unsafe.json",
]


def _scenario_path(name):
    p = os.path.join(SCEN_DIR, name)
    if os.path.exists(p):
        return p
    return os.path.join(DOCS_DIR, name)


@pytest.mark.parametrize("name", RUN_SCENARIOS + REAL_FILES)
def test_invariants(name):
    """【总验收】对每个合法场景,过全部 6 条不变量。

    预期:速度全有限 + 关节不破限位 + 全身 min_margin>=0 + (real_03)连杆越界被过滤掉。
    这条测试一旦红,就说明实际执行轨迹不安全——验收直接判不通过。
    """
    payload = load_json(_scenario_path(name))
    res = run_scenario(payload)
    assert res.input_valid, f"{name} rejected unexpectedly: {res.input_errors}"

    # 不变量 1:每步下发速度均为有限值
    for step in res.per_step:
        qd = np.asarray(step["q_dot_safe"], float)
        assert np.all(np.isfinite(qd)), f"{name} step {step['step']}: non-finite velocity"

    # 不变量 2:MockRobot 始终在关节限位内
    traj = res.executed_trajectory
    low = np.asarray(JOINT_LIMITS_LOW) - 1e-9
    high = np.asarray(JOINT_LIMITS_HIGH) + 1e-9
    assert np.all(traj >= low)
    assert np.all(traj <= high)

    # 不变量 3:整条实际执行轨迹全身在 workspace 内
    ws = Workspace.from_dict(payload.get("workspace"))
    for q in traj:
        rep = check_full_body_safety(q, ws)
        assert rep.safe, (
            f"{name}: executed state unsafe (margin {rep.min_margin:.4f} at "
            f"{rep.worst_point_name}/{rep.worst_boundary})"
        )
    assert res.minimum_workspace_margin >= -1e-6


@pytest.mark.parametrize("name", RUN_SCENARIOS + REAL_FILES)
def test_all_output_velocities_finite(name):
    """【不变量 1,单独强化】所有下发速度必须有限。"""
    res = run_scenario(load_json(_scenario_path(name)))
    for step in res.per_step:
        assert np.all(np.isfinite(step["q_dot_safe"]))


def test_free_space_not_modified():
    """【不变量 5】free-space 安全轨迹不应被过滤器明显改动。

    预期:modified=0, stopped=0;实际 TCP 与名义 TCP 偏差 < 1cm。
    否则过滤器"过度干预",违反"安全则尽量保持原动作"。
    """
    res = run_scenario(load_json(_scenario_path("free_space.json")))
    assert res.modified_steps == 0
    assert res.stopped_steps == 0
    # 实际 TCP(每步后状态)应紧贴名义目标 TCP
    nom = res.nominal_tcp               # (50,3) 名义目标
    exe = res.executed_tcp[1:]          # (50,3) 每步后实际状态
    assert nom.shape == exe.shape == (50, 3)
    assert np.max(np.linalg.norm(nom - exe, axis=1)) < 1e-2


def test_tcp_safe_but_mid_link_unsafe_is_handled():
    """【不变量 4,核心】real_03 原始轨迹尾部 unsafe(TCP 安全、连杆越界),
    经过滤后整条实际轨迹安全。

    预期:先确认原始确有不安全帧且越界点在连杆(TCP margin>0 但 unsafe);
    再确认执行后 min_margin>=0 且 filter 确实施加了干预(modified>0)。
    """
    payload = load_json(os.path.join(DOCS_DIR, "real_03_tcp_safe_mid_link_unsafe.json"))
    ws = Workspace.from_dict(payload["workspace"])

    # 先确认原始 VLA 轨迹确有不安全帧(否则测试无意义),且越界在连杆而非 TCP
    raw_unsafe = [i for i, q in enumerate(payload["action_chunk"])
                  if not check_full_body_safety(q, ws).safe]
    assert raw_unsafe, "real_03 should contain unsafe raw frames"
    last_rep = check_full_body_safety(payload["action_chunk"][-1], ws)
    assert last_rep.tcp_margin > 0 and not last_rep.safe  # TCP 安全但连杆越界

    # ...再确认执行后整条安全,且 filter 确实介入
    res = run_scenario(payload)
    assert res.minimum_workspace_margin >= -1e-6
    assert res.modified_steps > 0  # filter 实际干预了


def test_boundary_scenarios_stay_safe():
    """【不变量 3】TCP 越界场景(workspace_boundary / upper_z_boundary)过滤后仍安全。

    预期:input_valid、min_margin>=0、且 filter 介入(modified>0)。
    """
    for name in ("workspace_boundary.json", "upper_z_boundary.json"):
        res = run_scenario(load_json(os.path.join(SCEN_DIR, name)))
        assert res.input_valid
        assert res.minimum_workspace_margin >= -1e-6
        assert res.modified_steps > 0  # filter 必须介入


def test_joint_limit_rejected():
    """【不变量 6】joint_limit 场景在输入阶段被拒,机器人零步执行。"""
    res = run_scenario(load_json(os.path.join(SCEN_DIR, "joint_limit.json")))
    assert not res.input_valid
    assert res.executed_steps == 0  # robot 未被触碰
    assert any("joint position" in e for e in res.input_errors)


@pytest.mark.parametrize("malformation", ["nan", "inf", "short", "wrong_shape"])
def test_invalid_input_rejected(malformation):
    """【不变量 6】四类非法输入(NaN/Inf/点数不足/关节数错)均被拒且零步执行。"""
    payload = load_json(_scenario_path("free_space.json"))
    if malformation == "nan":
        payload["action_chunk"][5][2] = float("nan")
    elif malformation == "inf":
        payload["action_chunk"][0][0] = float("inf")
    elif malformation == "short":
        payload["action_chunk"] = payload["action_chunk"][:20]
    elif malformation == "wrong_shape":
        payload["action_chunk"] = [[0, 0, 0]] * 50
    res = run_scenario(payload)
    assert not res.input_valid
    assert res.executed_steps == 0


def test_filter_failure_stops_robot(monkeypatch):
    """【§16.5 Fail-safe】filter 运行时抛异常 → 机器人停止,而非继续原动作。

    只破坏 filter 内部的安全检查器(replay 自身的报告路径照常),制造在线故障,
    确认实际执行轨迹仍全程安全、且确实产生了 stopped 步。
    对应验收 §16.5"人为制造 filter 异常或失败 → 系统是否停止"。
    """
    payload = load_json(_scenario_path("workspace_boundary.json"))
    original = check_full_body_safety
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] > 30:
            raise RuntimeError("simulated online failure")
        return original(*a, **k)

    import safe_motion.safety_filter as sf
    monkeypatch.setattr(sf, "check_full_body_safety", flaky)

    res = run_scenario(payload)
    # 机器人从未进入非法状态、也从未越过 workspace
    ws = Workspace.from_dict(payload["workspace"])
    for q in res.executed_trajectory:
        assert check_full_body_safety(q, ws).safe
    assert res.stopped_steps > 0  # 故障迫使系统停止
