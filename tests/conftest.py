"""Shared pytest fixtures and path setup.

Run from the ``safe-motion/`` directory:  pytest -q
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))          # .../safe-motion/tests
PKG_ROOT = os.path.dirname(HERE)                            # .../safe-motion
PROJECT_ROOT = os.path.dirname(PKG_ROOT)                    # project root
sys.path.insert(0, PKG_ROOT)

SCEN_DIR = os.path.join(PKG_ROOT, "scenarios")
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")

REAL_FILES = [
    "real_01_lower_z_boundary.json",
    "real_02_upper_z_boundary.json",
    "real_03_tcp_safe_mid_link_unsafe.json",
]


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


@pytest.fixture
def docs_dir():
    return DOCS_DIR


@pytest.fixture
def scenarios_dir():
    return SCEN_DIR


@pytest.fixture
def real_payloads():
    """All three real measured scenarios as (name, dict)."""
    return [(n, load_json(os.path.join(DOCS_DIR, n))) for n in REAL_FILES]


@pytest.fixture
def default_workspace():
    from safe_motion.geometry import Workspace
    from safe_motion.config import DEFAULT_WORKSPACE
    return Workspace.from_dict(DEFAULT_WORKSPACE)
