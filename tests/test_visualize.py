"""Smoke tests for the renderers (static PNG + interactive HTML animation)."""
import os

import pytest

from safe_motion.geometry import Workspace
from safe_motion.replay import run_scenario

SCEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "scenarios")


def _result():
    import json
    return run_scenario(json.load(open(os.path.join(SCEN, "tcp_safe_mid_link_unsafe.json"))))


def test_static_png_renders(tmp_path):
    pytest.importorskip("matplotlib")
    from safe_motion.visualize import render_scenario
    from safe_motion.config import DEFAULT_WORKSPACE
    out = render_scenario(_result(), Workspace.from_dict(DEFAULT_WORKSPACE),
                          str(tmp_path / "x.png"), title="t")
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_animation_html_renders(tmp_path):
    pytest.importorskip("plotly")
    from safe_motion.visualize import render_animation
    from safe_motion.config import DEFAULT_WORKSPACE
    payload = _result()
    out = render_animation(payload, Workspace.from_dict(DEFAULT_WORKSPACE),
                           str(tmp_path / "anim.html"), title="t")
    html = open(out).read()
    assert "plotly-graph-div" in html      # a real plotly figure
    assert "slider" in html.lower()        # frame scrubber present
    assert len(html) > 50000               # non-trivial, multi-frame
