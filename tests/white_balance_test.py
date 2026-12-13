"""Tests for the as-shot white balance in raw2film's Kelvin and Tint."""

import numpy as np
import pytest
from spectral_film_lut.core.color_processing import CCT_to_XYZ

from raw2film import white_balance

SRGB_TO_XYZ = white_balance._SRGB_TO_XYZ


@pytest.mark.parametrize(("kelvin", "tint"), [(3200, 0.0), (5222, 0.15), (7500, -0.2)])
def test_kelvin_tint_round_trip(kelvin, tint):
    """The grey raw2film makes for a Kelvin/Tint maps back to that Kelvin/Tint."""
    found = white_balance.kelvin_tint_for_xyz(CCT_to_XYZ(kelvin, 0.18, tint))
    assert found[0] == pytest.approx(kelvin, rel=2e-3)
    assert found[1] == pytest.approx(tint, abs=2e-3)


def test_camera_multipliers_give_the_light_they_neutralise():
    """A camera that balanced for a light reports that light as its white balance."""
    light = np.asarray(CCT_to_XYZ(4000, 0.18, 0.2), dtype=np.float64).ravel()
    # A camera whose raw channels are linear sRGB.
    cam_xyz = np.linalg.inv(SRGB_TO_XYZ)
    camera_multipliers = 1 / (cam_xyz @ light)
    xyz = white_balance.neutral_xyz(cam_xyz, [1, 1, 1], camera_multipliers)
    kelvin, tint = white_balance.kelvin_tint_for_xyz(xyz)
    assert kelvin == pytest.approx(4000, rel=2e-3)
    assert tint == pytest.approx(0.2, abs=2e-3)


def test_unreadable_file_falls_back(tmp_path):
    """A file that is not a readable raw file gets the fallback white balance."""
    path = tmp_path / "broken.NEF"
    path.write_bytes(b"not a raw file")
    assert white_balance.as_shot_white_balance(str(path)) == white_balance.FALLBACK


def test_matches_within_slider_steps():
    """Values within a slider step count as the same white balance."""
    assert white_balance.matches((5200, 0.153), (5222, 0.153))
    assert white_balance.matches((5222, 0.15), (5222, 0.153))
    assert not white_balance.matches((5400, 0.153), (5222, 0.153))
    assert not white_balance.matches((5222, 0.17), (5222, 0.153))
