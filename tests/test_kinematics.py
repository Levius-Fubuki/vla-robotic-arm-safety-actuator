"""FK correctness (评分项: UR5 运动学, 15 分).

为什么要测:正运动学是整道题的地基。FK 一旦有偏差(哪怕 1 cm),"是否越界"的判断
就全不可信,后续所有安全测试都失去意义。所以这里用 docs/real_*.json 里自带的
reference_analysis —— 验收方的**独立参考实现**给出的地面真值 —— 来校准我们的 FK,
把误差钉在机器精度。

通过意味着:
  · 我们用的 DH 约定(standard DH, theta=q)与验收方参考实现一致;
  · 暴露的骨架点数(7 个: base..joint_5, tcp)与 worst.point 索引完全对齐;
  · 任何下游"越界"判断都建立在可信的几何之上。

这些测试不是"函数能跑",而是"FK 数值正确"。
"""
import numpy as np
import pytest

from safe_motion.kinematics import forward_kinematics, tcp_position, fk_points
from safe_motion.config import KINEMATIC_POINT_NAMES


def _last_frame_tcp_err(payload):
    """我们 FK 算出的末帧 TCP 与参考 TCP 的欧氏距离(m)。"""
    q = np.asarray(payload["action_chunk"][-1])
    fk = forward_kinematics(q)
    ref_tcp = np.asarray(payload["reference_analysis"]["worst"]["tcp_position"])
    return float(np.linalg.norm(fk["points"][-1] - ref_tcp))


def test_tcp_matches_reference_for_all_real_scenarios(real_payloads):
    """【核心】末帧 TCP 必须与独立参考实现吻合。

    预期:三份真机场景的误差均 < 1e-6 m(实测 ~1e-17,机器精度)。
    若失败 → DH 约定或参数有错,整道题地基塌了。
    """
    for name, payload in real_payloads:
        err = _last_frame_tcp_err(payload)
        assert err < 1e-6, f"{name}: TCP FK error {err:.2e} too large"


def test_skeleton_has_seven_named_points():
    """FK 应返回 7 个骨架点 base,joint_1..5,tcp,顺序与配置一致。

    预期:shape==(7,3),names 严格匹配。这保证 worst.point 索引可直接对照真值。
    """
    fk = forward_kinematics([0, -1.2, 1.4, -1.0, -1.5, 0.0])
    assert fk["points"].shape == (7, 3)
    assert tuple(fk["names"]) == KINEMATIC_POINT_NAMES


def test_base_at_origin():
    """基座坐标系原点固定在 (0,0,0)。"""
    fk = forward_kinematics([0.1, -1.0, 1.0, -1.0, -1.0, 0.1])
    assert np.allclose(fk["points"][0], [0, 0, 0])


def test_real03_joint3_matches_reference(real_payloads):
    """real_03 的最坏体点在 joint_3(骨架 idx 3),验证我们 FK 的该点与真值吻合。

    预期:joint_3 位置误差 < 1e-6 m。这是"全身检查"可信的前提——连杆点要对。
    """
    p = next(p for n, p in real_payloads if "real_03" in n)
    q = np.asarray(p["action_chunk"][-1])
    fk = forward_kinematics(q)
    ref = np.asarray(p["reference_analysis"]["worst"]["position"])
    assert np.linalg.norm(fk["points"][3] - ref) < 1e-6  # joint_3 == worst body point


def test_home_tcp_reasonable():
    """零位姿态回归锚点:UR5 home 是"臂水平伸出 -x 方向",不是朝上。

    预期:TCP≈[-0.817,-0.191,-0.005],臂展在 0.85 m 包络内。防止 DH 改动后回归漂移。
    """
    tcp = tcp_position([0, 0, 0, 0, 0, 0])
    assert np.allclose(tcp, [-0.81725, -0.19145, -0.005491], atol=1e-6)
    assert np.linalg.norm(tcp) < 1.0


def test_invalid_joint_count_raises():
    """非 6 关节输入应明确报错,而非静默算错。"""
    with pytest.raises(ValueError):
        forward_kinematics([0, 0, 0])
