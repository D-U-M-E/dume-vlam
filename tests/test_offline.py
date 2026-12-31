"""Needs no ROS, camera or Qwen: python3 -m pytest -q tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import dume_voice_v5 as v5  # noqa: E402


def test_everything_offline():
    v5.test()
