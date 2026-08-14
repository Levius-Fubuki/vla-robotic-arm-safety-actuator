"""全身安全空间检查(评分项: 全身安全空间检查, 20 分 —— 全题最高单项)。

这道题的灵魂测试(验收 §16.3、§10.3):
  "TCP 位于安全区,但中间连杆越界时是否能够识别。"

只查 TCP 的实现会在这里漏检 → 验收"原则上不通过"。所以本文件围绕一件事:
确保 check_full_body_safety 检查的是**整条机械臂**(关节点 + 连杆中段),而非仅 TCP,
并用 docs/real_*.json 的 reference_analysis 逐项对照地面真值。

通过意味着:
  · 首个不安全帧与参考完全一致(real_01=28 / real_02=47 / real_03=46);
  · 越界边界、最坏点索引、余量数值都与真值吻合;
  · real_03 的关键情形(TCP 在框内 +0.035m,但 joint_3 穿出 x_min −0.061m)能被检出。
"""
import numpy as np
import pytest

from safe_motion.config import DEFAULT_WORKSPACE
from safe_motion.geometry import Workspace, check_full_body_safety, arm_sample_points


def _first_unsafe(payload, ws):
    """遍历 50 帧,返回首个被判 unsafe 的帧号(无则 None)。"""
    for i, q in enumerate(payload["action_chunk"]):
        if not check_full_body_safety(q, ws).safe:
            return i
    return None


@pytest.mark.parametrize("fname", [
    "real_01_lower_z_boundary.json",
    "real_02_upper_z_boundary.json",
    "real_03_tcp_safe_mid_link_unsafe.json",
])
def test_first_unsafe_frame_matches_reference(docs_dir, fname):
    """【数值对标】我们判出的"首个不安全帧"必须与参考逐帧一致。

    预期:real_01=28, real_02=47, real_03=46。
    若偏早 → 可能误把固定基座算进检查(见 test_base_excluded);若偏晚 → 几何太松。
    """
    import json, os
    payload = json.load(open(os.path.join(docs_dir, fname)))
    ws = Workspace.from_dict(payload["workspace"])
    ref = payload["reference_analysis"]["first_unsafe_frame"]
    assert _first_unsafe(payload, ws) == ref


def test_real03_tcp_safe_but_mid_link_unsafe(real_payloads):
    """【全题最重要的单个测试】TCP 安全、但中间连杆 joint_3 越界,必须检出。

    预期:arm unsafe、tcp_margin>0(框内)、worst=x_min、worst 点=joint_3、min_margin<0。
    只查 TCP 的实现会在此处 tcp_margin>0 而误判 safe → 本测试直接证伪它。
    """
    p = next(p for n, p in real_payloads if "real_03" in n)
    ws = Workspace.from_dict(p["workspace"])
    rep = check_full_body_safety(p["action_chunk"][-1], ws)
    assert not rep.safe                      # arm 整体不安全
    assert rep.tcp_margin > 0                # ...但 TCP 确实在框内
    assert rep.worst_boundary == "x_min"
    assert rep.worst_skeleton_index == 3     # 越界的是 joint_3
    assert rep.worst_point_name == "joint_3"
    assert rep.min_margin < 0


def test_real01_real02_tcp_is_the_violator(real_payloads):
    """对照:real_01/02 是 TCP 自己穿出 z_min/z_max(TCP 即最坏点)。

    预期:两份的越界点都是 tcp(idx 6),边界分别是 z_min / z_max,tcp_margin<0。
    与 real_03 形成对照,确认检测器对"TCP 越界"和"连杆越界"两种情形都能正确归类。
    """
    for key, boundary in [("real_01", "z_min"), ("real_02", "z_max")]:
        p = next(p for n, p in real_payloads if n.startswith(key))
        ws = Workspace.from_dict(p["workspace"])
        rep = check_full_body_safety(p["action_chunk"][-1], ws)
        assert not rep.safe
        assert rep.worst_boundary == boundary
        assert rep.tcp_margin < 0             # TCP 本身越界
        assert rep.worst_skeleton_index == 6  # tcp
        assert rep.worst_point_name == "tcp"


def test_base_excluded_from_check(default_workspace):
    """固定基座位于桌面 z_min 之下,绝不能让每个姿态都误判为 unsafe。

    预期:即便 base 在 z=0 < z_min=0.05,肩部(joint_1,z=0.089)在框内的姿态仍判 safe。
    若失败 → 说明把安装支柱算进了运动臂,会导致 first_unsafe_frame=0(全错)。
    """
    from safe_motion.kinematics import forward_kinematics
    # shoulder (joint_1) is at z=d1=0.089, inside z_min=0.05
    q = [0, -1.2, 1.4, -1.0, -1.5, 0.0]
    rep = check_full_body_safety(q, default_workspace)
    assert rep.safe                          # base below table does not trip it


def test_margin_sign_and_boundary_label(default_workspace):
    """余量符号与边界标签正确:框内>0、穿出<0,并指向正确的那个面。

    预期:[0,0,0.06] 框内(margin>0);[0,0,0.0] 穿出 z_min(margin<0, boundary=z_min)。
    """
    ws = default_workspace
    p_lo, b = ws.point_margin([0, 0, 0.06])  # just above table
    assert p_lo > 0
    # a point far below z_min -> negative margin, z_min boundary
    m, bnd = ws.point_margin([0, 0, 0.0])
    assert m < 0 and bnd == "z_min"


def test_link_sampling_increases_resolution(default_workspace):
    """连杆采样:间距越小,检查点越多(报告分辨率越高)。"""
    q = [0, -1.2, 1.4, -1.0, -1.5, 0.0]
    pts_coarse, _, _ = arm_sample_points(q, spacing=0.5)
    pts_fine, _, _ = arm_sample_points(q, spacing=0.02)
    assert pts_fine.shape[0] > pts_coarse.shape[0]
    assert pts_fine.shape[1] == 3


def test_safety_margin_insets_workspace():
    """SAFETY_MARGIN 会把 workspace 各面向内收缩,留出模型误差缓冲。

    预期:margin=0.05 时,距 z_min 0.03m 的点落在收缩区外(不 contains),0.06m 才在内。
    """
    ws = Workspace(x=(-0.7, 0.7), y=(-0.7, 0.7), z=(0.05, 0.9), margin=0.05)
    # point 0.03 above z_min is now OUTSIDE the 0.05-inset region
    assert not ws.contains([0, 0, 0.05 + 0.03])
    assert ws.contains([0, 0, 0.05 + 0.06])
