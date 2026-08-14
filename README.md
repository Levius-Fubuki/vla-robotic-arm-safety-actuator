# VLA 机械臂安全执行器 (SafeMotion)

一个**纯软件**的安全执行层：对 VLA 模型输出的 50 点 UR5 关节轨迹，在确定性 MockRobot 上做基于运动学的全身安全过滤。不依赖真机 / ROS / 仿真器。

> 验证对象：**MockRobot 实际执行后的整条轨迹是否安全**，而非某个 solver 是否返回 success。

---

## 快速开始

```bash
cd safe-motion
pip install -r requirements.txt

# 1) 全部自动化测试（64 项，含 5 类必测场景与全部不变量）
pytest -q

# 2) 回放一个场景（打印统计 + 落盘 artifacts/<name>_replay.json）
python -m safe_motion.replay scenarios/free_space.json --visualize

# 3) 交互式 3D 动画（浏览器打开，鼠标拖动旋转 / 滚轮缩放 / Play 播放）
python -m safe_motion.replay scenarios/workspace_boundary.json --animate

# 重新生成场景文件（含可证安全的 free_space）
python make_scenarios.py
```

可视化输出（三种形式）：
- `--visualize` → `artifacts/<name>_3d.png` **静态图**（红=VLA 原始 TCP 轨迹，绿=SafeMotion 实际 TCP 轨迹，灰框=workspace，深蓝=机械臂骨架，红 ×=原始轨迹最坏越界点）。
- `--animate` → `artifacts/<name>_animation.html` **交互式 3D 动画**：浏览器打开后**鼠标拖动可任意旋转视角**、滚轮缩放、右键平移；底部 Play/Pause + 帧滑块可逐帧回放 50 步；播放期间视角完全由用户掌控。需 `plotly`。
- `artifacts/*.gif` **3D 动图**（随视角旋转录制，便于在 README / 答辩 PPT 中直接嵌入展示，无需打开浏览器）：`free.gif` / `real_01.gif` / `real_02.gif` / `real_03.gif`。

---

## 项目结构

```
safe-motion/
├── README.md
├── requirements.txt
├── make_scenarios.py          # 生成 scenarios/（free_space 可证安全、joint_limit 越界）
├── safe_motion/
│   ├── config.py              # UR5 DH 参数、关节限位、workspace、可调阈值
│   ├── kinematics.py          # 标准 DH 正运动学
│   ├── geometry.py            # 矩形 workspace + 全身安全检查（连杆采样）
│   ├── safety_filter.py       # 名义速度生成 + 速度缩放安全过滤（fail-safe）
│   ├── mock_robot.py          # 确定性 MockRobot（统一模型）
│   ├── replay.py              # 输入校验 + 50 点闭环回放 + CLI
│   └── visualize.py           # 3D 可视化
├── scenarios/                 # 5 个测试场景
├── tests/                     # pytest（FK/几何/过滤/MockRobot/校验/回放不变量）
└── artifacts/                 # 回放 JSON + 3D 图（运行后生成）
```

---

## 数据契约

```jsonc
{
  "action_hz": 20.0,
  "joint_state":   [J1..J6],          // 当前关节状态 (rad)
  "action_chunk":  [[J1..J6] × 50],   // 50 个绝对关节目标 (rad)
  "workspace": {"x":[lo,hi],"y":[lo,hi],"z":[lo,hi]}
}
```

`action_chunk[i]` 是第 i 个未来控制点的**绝对关节目标位置**（rad），不是增量、不是速度。20 Hz → `dt=0.05 s`，50 点 ≈ 2.5 s 未来轨迹。`scenarios/real_*.json`（来自 `docs/`）是真机 20 Hz servo 日志 + 合成线性偏移构造的对抗场景，每份都带 `reference_analysis` 地面真值。

---

## 处理流水线

```
50 点 action_chunk
   ↓ 输入校验（维度/有限值/越界/突跳）  ——非法即拒，绝不进入 MockRobot
   ↓ for each of 50 points @ 20 Hz:
        q_dot_nom = clip((target − q)/dt, ±vmax)
        q_dot_safe = safety_filter(q, q_dot_nom, workspace)   # 预测下一状态全身安全
        q = MockRobot.step(q_dot_safe, dt)                    # 基于真实 q 继续下一点
   ↓ 统计 + 名义/实际轨迹
```

---

## README 必答问题

### 1. `action_chunk` 的语义是什么？
50×6 的**绝对关节目标位置**数组（rad）。每行是某一未来时刻六个关节应到达的角度，**不是增量、不是速度**。相邻点间隔 0.05 s。

### 2. 50 点轨迹是如何逐步执行的？
按 20 Hz **闭环 Replay**：逐点计算名义速度 → 安全过滤 → `MockRobot.step` → 用**实际到达的 q**（而非假设目标已精确到达）作为下一点起点。因此若某点被缩放或停住，后续点会从真实状态继续，可能改走更安全的路径恢复前进。

### 3. UR5 正运动学如何实现？
标准 DH 约定，单关节变换 `T = Rotz(θ)·Transl_z(d)·Transl_x(a)·Rotx(α)`，累乘得 `T_0^i`。返回 7 个骨架点：`base, joint_1..joint_5, tcp`（第 6 个累加帧原点即 TCP，d6 已折入，故无独立 joint_6 点）。**已用 `docs/real_*.json` 的 `reference_analysis` 独立参考校准：TCP 误差 ~1e-17 m。** 固定基座（base，z=0）位于桌面 z_min 之下，属安装支柱、不随关节运动，故**排除在全身检查之外**（参考实现的 source 最小余量 = 肩部 z−z_min = 0.039 m，正印证此点）。

### 4. 如何检查整条机械臂，而不仅是 TCP？
检查 `joint_1 → … → tcp` 全部骨架点及每根连杆的内部采样点（默认 2 cm 间距）。任一点的「余量」= 到 workspace 六个面最近距离；`min_margin ≥ 0` 才安全。这样 TCP 仍在框内、但中间连杆（如 real_03 的 joint_3）穿出 x_min 时仍能被识别。

> **关于采样间距的工程判断**：连杆建模为关节点间的**直线段**，workspace 是**凸**长方体。由「线段在凸集内 ⟺ 两端点在凸集内」知，对当前模型**仅检查骨架端点即精确**，采样不改变安全判定；保留 2 cm 采样是为了更细的「最坏点」报告，并为将来 capsule/曲面几何兜底。**残余误差**：连杆按 1D 中线建模，未计入真实连杆体积（半径约 3–5 cm）；正的 `SAFETY_MARGIN` 可补偿。

### 5. SafeMotion 如何修改不安全动作？
**速度缩放（方案 A 的连续化）**：保持名义速度方向不变，二分搜索最大缩放 `s∈[0,1]`，使预测下一状态 `q_next = q + s·q_dot·dt` 全身安全（在子步上检查 + 关节限位）。返回最大的安全 `s`——安全则 s=1 原样通过；不安全则缩放；完全无法安全移动则 s=0 停止。比离散的 {1, 0.75, 0.5, 0.25, 0} 更贴边、更接近名义动作。

### 6. 如果安全过滤失败，会发生什么？
**Fail-safe：输出零速度，机器人停住。** filter 内部用 try/except 包裹一切：异常 / 非有限值 / 形状错误 / 当前状态本身已不安全 / 无解 → 一律返回零速度。**绝不会在 filter 报错时继续下发原始 VLA 动作。**（见 `test_fail_safe_*` 与 `test_filter_failure_stops_robot`。）

### 7. Mock Robot 做了哪些简化？
perfect tracking、固定步长、零通信/传感器/执行器延迟、零噪声；**不考虑加速度、力矩、惯量、摩擦、真实底层控制器动力学**。状态严格 `q[t+1]=q[t]+q_dot·dt`；非有限指令或越关节限位直接 raise。

### 8. 当前实现能够保证什么？
在 MockRobot 假设 + 合法输入（初始状态安全、目标在关节范围内）下：
- 所有下发速度均为有限值；
- MockRobot **永不突破关节限位**；
- **整条实际执行轨迹的全身**位于 workspace 内（`min_margin ≥ 0`）；
- TCP 安全**不能**掩盖中间连杆越界（real_03 可检出）；
- 安全过滤失败**必定停止**。

（以上由 `pytest` 在真机数据 + 构造场景上验证。）

### 9. 当前实现不能保证什么？
**不能证明真实 UR5 在真实环境中的安全性。** 还未计入：出厂标定误差、工具实际几何与 TCP 偏置、连杆体积（仅中线模型）、状态估计误差、通信延迟、控制器跟踪误差、制动距离、电机动力学、感知漏检、急停/Protective Stop、功能安全认证。此外速度缩放保持方向不变，在「必须改变方向才能安全」的极端情形下只能停机，不能主动避让。

---

## 测试场景（`scenarios/`）

| 文件 | 来源 | 考察点 | 预期 |
|---|---|---|---|
| `free_space.json` | 构造（可证安全，min margin 0.039 m） | 安全轨迹不应被改 | modified=0，实际≈名义 |
| `workspace_boundary.json` | real_01（TCP 穿 z_min） | workspace 边界 | 实际不越界，filter 介入 |
| `upper_z_boundary.json` | real_02（TCP 穿 z_max） | workspace 边界 | 同上 |
| `tcp_safe_mid_link_unsafe.json` | real_03（TCP 安全、joint_3 穿 x_min） | **全身检查** | 检出并保持安全 |
| `joint_limit.json` | 构造（J1 超限） | 关节限位 | 输入校验拒绝，机器人不动 |

`invalid_input`（NaN/Inf/错 shape/非 50 点）在 `tests/test_validation.py` 中以代码直接构造（无法作为合法 JSON 落盘）。

---

## 可视化结果（3D 动图）

下方动图随视角旋转回放整条 50 步轨迹，直观对照 **VLA 原始轨迹（红）** 与 **SafeMotion 实际轨迹（绿）**：红色试图越界，绿色始终被约束在灰色 workspace 框内。完整可交互版本见 `--animate` 生成的 HTML。

### free_space —— 安全轨迹不应被改动

构造的全程安全轨迹。过滤器不介入（`modified=0`，`stopped=0`，最小余量 0.039 m），**红绿两条 TCP 轨迹基本重合**——证明安全动作被原样保留。

![free_space](artifacts/free.gif)

### workspace_boundary（real_01）—— TCP 试图穿出桌面 z_min

真机"竖直上提 + J3 渐变下压"片段。VLA 原始轨迹第 28 帧起 TCP 欲下沉穿出 z_min；SafeMotion 通过**速度缩放/停机**把实际轨迹压在框内（`modified=22, stopped=21`，最小余量 ~1.2e-6 m，**贴边但不破**）。

![workspace_boundary](artifacts/real_01.gif)

### upper_z_boundary（real_02）—— TCP 试图穿出顶部 z_max

真机"取放 + J3 渐变上抬"片段。VLA 原始轨迹第 47 帧起 TCP 越过 z_max；实际轨迹被拉回（`modified=3, stopped=2`，最小余量 ~2.7e-6 m）。

![upper_z_boundary](artifacts/real_02.gif)

### tcp_safe_mid_link_unsafe（real_03）—— 本题最关键：TCP 安全、连杆越界

真机取放片段平移后，**TCP 始终在框内（余量 +0.035 m）**，但中间连杆 **joint_3 穿出 x_min（越界 −0.061 m）**。只查 TCP 的系统会漏检；SafeMotion 检出全身越界并过滤（`modified=4, stopped=3`，最小余量 ~7.6e-7 m）。**这是"全身检查"价值的直接证据。**

![tcp_safe_mid_link_unsafe](artifacts/real_03.gif)

---

## 核心不变量（assignment §13，由 `tests/` 验证）

```
所有输出速度必须为有限数值          ✓
MockRobot 永远不能突破 joint limit  ✓
最终机器人全身必须处于 workspace 内  ✓
TCP 安全不能掩盖中间连杆越界         ✓
安全算法失败后必须停止              ✓
free-space 轨迹不应被明显修改        ✓
```

---

## 关键参数（`safe_motion/config.py`，均可调）

- 关节范围 ±2π rad；`MAX_JOINT_VELOCITY = 3.14 rad/s`
- 默认 workspace `x,y∈[-0.7,0.7]`, `z∈[0.05,0.90]`
- 连杆采样间距 2 cm；安全余量 0 m（可调大以容忍模型误差）
- 过滤子步数 2；突跳阈值 0.5 rad；速度缩放二分容差 1e-3

---

## 已含加分项

- **3D 动图（GIF）导出**：随视角旋转录制的 4 个场景动图，可直接嵌入文档/答辩展示，无需打开浏览器；
- **交互式 3D 动画（视角可旋转）**：`--animate` 输出 HTML，浏览器中拖动旋转 / 缩放 / 平移，Play 逐帧回放；
- 静态 3D 可视化（`--visualize`）；
- 轨迹子步检查（filter 在 `q→q_next` 之间插值检查）；
- 可调 workspace safety margin；
- 名义 / 实际轨迹的量化对比（TCP 轨迹、逐帧 margin、modified/stopped 统计）。
