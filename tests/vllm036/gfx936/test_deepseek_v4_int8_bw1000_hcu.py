"""Exact BW1000 V4 clamp10 and changed-route Graph qualification."""

from pathlib import Path
import runpy

import pytest

pytestmark = pytest.mark.hcu


def test_deepseek_v4_clamp10_local_experts_and_changed_route_graph():
    helper = Path(__file__).resolve().parents[1] / '_deepseek_v4_int8_device.py'
    runpy.run_path(str(helper))['run_component']('gfx936')


def test_deepseek_v4_nonuniform_scales_and_changed_route_graph():
    helper = Path(__file__).resolve().parents[1] / '_deepseek_v4_int8_device.py'
    runpy.run_path(str(helper))['run_component']('gfx936', 'nonuniform')


@pytest.mark.parametrize('variant', ['ep4', 'ep8', 'plain', 'limit'])
def test_channel_int8_shards(variant):
    helper = Path(__file__).resolve().parents[1] / '_deepseek_v4_int8_device.py'
    runpy.run_path(str(helper))['run_component']('gfx936', variant)
