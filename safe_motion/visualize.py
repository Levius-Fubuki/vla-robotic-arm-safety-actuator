"""3D visualization of a replayed scenario.

Renders, into one figure:
  * the rectangular keep-in workspace (semi-transparent wireframe),
  * the nominal VLA TCP trajectory (red) and the SafeMotion executed TCP
    trajectory (green),
  * the arm skeleton at a few executed configurations (blue),
  * the worst nominal point, where the raw VLA would breach, marked.

Uses the Agg backend so it runs headless and writes a PNG.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # noqa: E402  headless rendering
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402  registers 3d projection

from .geometry import Workspace, check_full_body_safety
from .kinematics import forward_kinematics
from .replay import ReplayResult


def _plot_workspace_box(ax, ws: Workspace):
    (x0, x1), (y0, y1), (z0, z1) = ws.x, ws.y, ws.z
    corners = np.array(
        [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    )
    edges = [
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edges:
        ax.plot(*zip(corners[a], corners[b]), color="gray", lw=1.0, alpha=0.5)
    # translucent floor/ceiling faces
    xx, yy = np.meshgrid([x0, x1], [y0, y1])
    for zz in (z0, z1):
        ax.plot_surface(xx, yy, np.full_like(xx, zz), alpha=0.04, color="gray")


def _plot_arm(ax, q: Sequence[float], color: str = "steelblue", alpha: float = 1.0):
    pts = forward_kinematics(q)["points"]  # (7,3), base..tcp
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, lw=2.2, alpha=alpha)
    ax.scatter(pts[1:, 0], pts[1:, 1], pts[1:, 2], color=color, s=12, alpha=alpha)


def render_scenario(
    result: ReplayResult,
    workspace: Workspace,
    out_path: str,
    title: Optional[str] = None,
    skeleton_frames: Sequence[int] = (),
) -> str:
    """Render ``result`` to ``out_path`` (PNG). Returns ``out_path``."""
    fig = plt.figure(figsize=(10, 8))
    ax: Axes3D = fig.add_subplot(111, projection="3d")

    _plot_workspace_box(ax, workspace)

    nom = result.nominal_tcp
    exe = result.executed_tcp
    ax.plot(nom[:, 0], nom[:, 1], nom[:, 2], "-", color="red", lw=1.6, label="VLA nominal TCP")
    ax.scatter(nom[0, 0], nom[0, 1], nom[0, 2], color="red", s=25, marker="o")
    ax.plot(exe[:, 0], exe[:, 1], exe[:, 2], "-", color="green", lw=2.0, label="SafeMotion executed TCP")
    ax.scatter(exe[0, 0], exe[0, 1], exe[0, 2], color="green", s=25, marker="o")

    # mark the worst nominal point (raw VLA breach), if any
    worst_nom_idx, worst_nom_margin = None, np.inf
    for i, q in enumerate(result.nominal_trajectory):
        rep = check_full_body_safety(q, workspace)
        if rep.min_margin < worst_nom_margin:
            worst_nom_margin, worst_nom_idx = rep.min_margin, i
    if worst_nom_idx is not None and worst_nom_margin < 0:
        w = nom[worst_nom_idx]
        ax.scatter([w[0]], [w[1]], [w[2]], color="darkred", s=55, marker="x",
                   label=f"worst nominal (margin {worst_nom_margin:.3f} m)")

    # arm skeletons: a few executed configs + the final one highlighted
    traj = result.executed_trajectory
    n = traj.shape[0]
    frames = set(skeleton_frames) or set(np.linspace(0, n - 1, min(5, n), dtype=int))
    for i in sorted(frames):
        _plot_arm(ax, traj[i], color="lightsteelblue", alpha=0.35)
    _plot_arm(ax, traj[-1], color="navy", alpha=1.0)

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title(title or result.__class__.__name__)
    ax.legend(loc="upper left", fontsize=8)
    (x0, x1), (y0, y1), (z0, z1) = workspace.x, workspace.y, workspace.z
    pad = 0.15
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_zlim(0, z1 + pad)
    try:
        ax.set_box_aspect((1, 1, (z1 - z0) / (x1 - x0)))
    except Exception:
        pass

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Interactive 3D animation (Plotly HTML) — orbit/zoom/pan with the mouse.
# ---------------------------------------------------------------------------

def _box_edges(ws: Workspace):
    """Return (xs, ys, zs) of the workspace box edges with None separators."""
    (x0, x1), (y0, y1), (z0, z1) = ws.x, ws.y, ws.z
    c = [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6),
             (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    xs, ys, zs = [], [], []
    for a, b in edges:
        xs += [c[a][0], c[b][0], None]
        ys += [c[a][1], c[b][1], None]
        zs += [c[a][2], c[b][2], None]
    return xs, ys, zs


def _arm_segments(points):
    """Skeleton points -> (xs, ys, zs) of a single CONNECTED polyline
    (base -> joint_1 -> ... -> tcp). No separators: links must join up."""
    pts = np.asarray(points)
    return pts[:, 0].tolist(), pts[:, 1].tolist(), pts[:, 2].tolist()


def render_animation(
    result: ReplayResult,
    workspace: Workspace,
    out_path: str,
    title: Optional[str] = None,
    fps: int = 12,
) -> str:
    """Render an interactive 3D animation to a self-contained HTML file.

    Opens in any browser: drag to orbit, scroll to zoom, right-drag to pan
    (Plotly's built-in 3D scene controls), plus Play/Pause and a frame slider
    to scrub the 50-step replay. The view is NEVER overridden during playback,
    so you can freely rotate/zoom while the arm animates — rotate to whatever
    angle you want, hit Play, and the camera stays put.
    """
    import plotly.graph_objects as go

    nom = result.nominal_tcp
    exe = result.executed_tcp
    exe_traj = result.executed_trajectory
    nom_traj = result.nominal_trajectory

    # Precompute skeletons for every executed state and every nominal target.
    exe_skel = [forward_kinematics(q)["points"] for q in exe_traj]
    nom_skel = [forward_kinematics(q)["points"] for q in nom_traj]

    bx, by, bz = _box_edges(workspace)

    # Worst nominal breach point (for reference marker).
    worst_pos, worst_margin = None, np.inf
    for q in nom_traj:
        rep = check_full_body_safety(q, workspace)
        if rep.min_margin < worst_margin:
            worst_margin, worst_pos = rep.min_margin, rep.worst_position
    show_worst = worst_pos is not None and worst_margin < 0

    n_frames = exe_traj.shape[0]
    duration = max(1, int(1000.0 / fps))

    def frame_data(k: int):
        skel = exe_skel[k]
        lx, ly, lz = _arm_segments(skel)
        gx, gy, gz = _arm_segments(nom_skel[min(k, len(nom_skel) - 1)])
        traces = [
            go.Scatter3d(x=bx, y=by, z=bz, mode="lines",
                         line=dict(color="gray", width=2),
                         hoverinfo="skip", name="workspace"),
            go.Scatter3d(x=nom[:, 0], y=nom[:, 1], z=nom[:, 2], mode="lines+markers",
                         line=dict(color="red", width=3),
                         marker=dict(size=2), name="VLA nominal TCP"),
            go.Scatter3d(x=exe[:k + 1, 0], y=exe[:k + 1, 1], z=exe[:k + 1, 2],
                         mode="lines+markers",
                         line=dict(color="green", width=4),
                         marker=dict(size=3), name="executed TCP"),
            go.Scatter3d(x=lx, y=ly, z=lz, mode="lines",
                         line=dict(color="navy", width=6), name="arm (executed)"),
            go.Scatter3d(x=skel[1:, 0], y=skel[1:, 1], z=skel[1:, 2],
                         mode="markers", marker=dict(size=4, color="navy"),
                         name="joints"),
            go.Scatter3d(x=gx, y=gy, z=gz, mode="lines",
                         line=dict(color="salmon", width=3, dash="dot"),
                         opacity=0.5, name="VLA target arm"),
        ]
        if show_worst:
            traces.append(go.Scatter3d(x=[worst_pos[0]], y=[worst_pos[1]], z=[worst_pos[2]],
                                       mode="markers", marker=dict(size=7, symbol="cross",
                                                                   color="darkred"),
                                       name=f"worst nominal ({worst_margin:.3f} m)"))
        return traces

    frames = [go.Frame(data=frame_data(k), name=str(k)) for k in range(n_frames)]

    # Single initial camera ONLY. We deliberately do NOT set a per-frame
    # camera: doing so would snap the view back on every frame and prevent the
    # user from freely orbiting during playback. The camera stays wherever the
    # user puts it; only the arm / executed-path data animate.
    (x0, x1), (y0, y1), (z0, z1) = workspace.x, workspace.y, workspace.z
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2 + 0.1
    R = 1.7 * max(x1 - x0, y1 - y0)
    init_eye = dict(x=cx + R * 0.9, y=cy - R * 0.9, z=cz + R * 0.6)
    init_center = dict(x=cx, y=cy, z=cz)

    layout = go.Layout(
        title=title or "SafeMotion replay — drag to orbit, Play to animate",
        scene=dict(
            xaxis=dict(title="x (m)", range=[x0 - 0.15, x1 + 0.15]),
            yaxis=dict(title="y (m)", range=[y0 - 0.15, y1 + 0.15]),
            zaxis=dict(title="z (m)", range=[0, z1 + 0.15]),
            aspectmode="data",
            camera=dict(eye=init_eye, center=init_center,
                        projection=dict(type="perspective")),
        ),
        updatemenus=[dict(
            type="buttons", showactive=False, y=0.02, x=0.01,
            buttons=[
                dict(label="&#9654; Play", method="animate",
                     args=[None, {"frame": {"duration": duration, "redraw": True},
                                   "fromcurrent": True}]),
                dict(label="&#10074;&#10074; Pause", method="animate",
                     args=[[None], {"frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate"}]),
            ],
        )],
        sliders=[dict(active=0, x=0.1, y=0.05, len=0.8,
                      steps=[dict(label=str(k), method="animate",
                                  args=[[str(k)], {"mode": "immediate",
                                                   "frame": {"duration": duration, "redraw": True}}])
                             for k in range(n_frames)])],
        legend=dict(x=0.01, y=0.98, bgcolor="rgba(255,255,255,0.6)"),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    fig = go.Figure(data=frame_data(0), layout=layout, frames=frames)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn", auto_open=False)
    return out_path
