"""Tests for blending a DNG's two colour matrices (the DNG standard)."""

import numpy as np
import pytest

from raw2film import dng_color, neutral, white_balance

# Leica M (Typ 262): tungsten (A) and daylight (D65) matrices.
CM_A = np.array([0.7571, -0.2249, -0.0223, -0.4171, 1.3145, 0.1062, -0.0357, 0.1601, 0.7591])
CM_D65 = np.array([0.6653, -0.1486, -0.0611, -0.4221, 1.3303, 0.0929, -0.0881, 0.2416, 0.7226])


def _text(values):
    return " ".join(str(v) for v in np.ravel(values))


def _metadata(**extra):
    metadata = {
        "EXIF:ColorMatrix1": _text(CM_A),
        "EXIF:ColorMatrix2": _text(CM_D65),
        "EXIF:CalibrationIlluminant1": 17,
        "EXIF:CalibrationIlluminant2": 21,
    }
    metadata.update(extra)
    return metadata


@pytest.fixture
def profile():
    """Build the Leica M (Typ 262) profile."""
    return dng_color.profile_from_metadata(_metadata(), key=("test.dng", 1.0))


def test_profile_reads_both_matrices(profile):
    """Both matrices and their lights are read."""
    assert profile.kelvin == (2856.0, 6504.0)
    np.testing.assert_allclose(profile.color_matrices[0], CM_A.reshape(3, 3))
    np.testing.assert_allclose(profile.color_matrices[1], CM_D65.reshape(3, 3))
    assert profile.forward_matrices is None


def test_matrices_are_ordered_by_temperature():
    """A file listing daylight first is read the same way."""
    swapped = dng_color.profile_from_metadata(
        {
            "EXIF:ColorMatrix1": _text(CM_D65),
            "EXIF:ColorMatrix2": _text(CM_A),
            "EXIF:CalibrationIlluminant1": 21,
            "EXIF:CalibrationIlluminant2": 17,
        }
    )
    assert swapped.kelvin == (2856.0, 6504.0)
    np.testing.assert_allclose(swapped.color_matrices[0], CM_A.reshape(3, 3))


@pytest.mark.parametrize(
    "metadata",
    [
        {"EXIF:ColorMatrix1": _text(CM_D65), "EXIF:CalibrationIlluminant1": 21},
        _metadata(**{"EXIF:CalibrationIlluminant2": 17}),  # same light twice
        _metadata(**{"EXIF:CalibrationIlluminant2": 255}),  # other light source
        _metadata(**{"EXIF:ColorMatrix2": "1 2 3"}),
    ],
)
def test_nothing_to_blend_gives_no_profile(metadata):
    """Files with nothing to blend keep LibRaw's conversion."""
    assert dng_color.profile_from_metadata(metadata) is None


def test_non_dng_files_have_no_profile(tmp_path):
    """Other raw files are not read and get no correction."""
    path = tmp_path / "photo.NEF"
    path.write_bytes(b"not read")
    assert dng_color.load_profile(str(path)) is None
    assert dng_color.correction(None, 3000, 0.0) is None


def test_weight_follows_the_dng_standard(profile):
    """The blend is linear in inverse colour temperature, clamped at both lights."""
    assert profile.weight(2000) == 1.0
    assert profile.weight(2856) == 1.0
    assert profile.weight(6504) == 0.0
    assert profile.weight(9000) == 0.0
    middle = 1 / (0.5 / 2856 + 0.5 / 6504)  # halfway in inverse temperature
    assert profile.weight(middle) == pytest.approx(0.5)


def _dcraw_style(xyz_to_camera, camera, white):
    """White balance on the camera channels, then the row-normalised matrix (dcraw, ART)."""
    cam_rgb = xyz_to_camera @ dng_color._SRGB_TO_XYZ
    cam_rgb = cam_rgb / cam_rgb.sum(axis=1, keepdims=True)
    to_xyz = dng_color._SRGB_TO_XYZ @ np.linalg.inv(cam_rgb)
    return to_xyz @ (camera / (xyz_to_camera @ white))  # white -> D65


def _after_raw2film_adaptation(xyz, white):
    """Adapt scene XYZ from the white to D65, as raw2film's input stage does."""
    d65 = neutral._rec709_white_xyz()
    return dng_color._bradford(white, d65) @ xyz


@pytest.mark.parametrize(("kelvin", "tint"), [(2700, 0.5), (4000, 0.0), (7000, -0.3)])
def test_white_balance_is_applied_to_the_camera_channels(kelvin, tint):
    """With one matrix, colours come out as dcraw and ART make them."""
    profile = dng_color.single_matrix_profile(CM_D65.reshape(3, 3))
    white = dng_color.white_xyz(kelvin, tint)
    camera = np.array([0.31, 0.22, 0.09])  # some warm colour's raw values
    decoded = profile.decode_matrix @ camera
    ours = _after_raw2film_adaptation(dng_color.correction(profile, kelvin, tint) @ decoded, white)
    expected = _dcraw_style(CM_D65.reshape(3, 3), camera, white)
    np.testing.assert_allclose(ours / ours[1], expected / expected[1], rtol=1e-6)


def test_tungsten_uses_the_tungsten_matrix(profile):
    """Below 2856 K the conversion is the tungsten matrix's."""
    white = dng_color.white_xyz(2700, 0.2)
    camera = np.array([0.35, 0.2, 0.05])
    decoded = profile.decode_matrix @ camera
    ours = _after_raw2film_adaptation(dng_color.correction(profile, 2700, 0.2) @ decoded, white)
    expected = _dcraw_style(CM_A.reshape(3, 3), camera, white)
    np.testing.assert_allclose(ours / ours[1], expected / expected[1], rtol=1e-6)


@pytest.mark.parametrize(("kelvin", "tint"), [(2800, 0.0), (3500, 0.5), (5000, -0.3)])
def test_white_stays_white_and_keeps_its_brightness(profile, kelvin, tint):
    """A surface the white balance calls white decodes to that white, at the same Y."""
    white = dng_color.white_xyz(kelvin, tint)
    camera = profile.xyz_to_camera(kelvin) @ white  # its raw camera values
    decoded = profile.decode_matrix @ camera
    corrected = dng_color.correction(profile, kelvin, tint) @ decoded
    assert corrected[1] == pytest.approx(decoded[1])
    np.testing.assert_allclose(corrected / corrected[1], white, rtol=1e-9)


def test_forward_matrices_map_white_to_white():
    """With forward matrices the camera's white still lands on the chosen white."""
    forward = np.array([0.7, 0.15, 0.1, 0.28, 0.7, 0.02, 0.0, 0.1, 0.72])
    profile = dng_color.profile_from_metadata(
        _metadata(**{"EXIF:ForwardMatrix1": _text(forward), "EXIF:ForwardMatrix2": _text(forward)})
    )
    assert profile.forward_matrices is not None
    white = dng_color.white_xyz(3300, 0.1)
    camera = profile.xyz_to_camera(3300) @ white
    corrected = dng_color.correction(profile, 3300, 0.1) @ profile.decode_matrix @ camera
    np.testing.assert_allclose(corrected / corrected[1], white, rtol=1e-9)


def test_raw_output_matches_libraws_scaling(profile):
    """Daylight-white camera values, scaled like LibRaw does, decode to D65 white."""
    d65 = dng_color._SRGB_TO_XYZ @ np.ones(3)
    camera = profile.xyz_to_camera(6504) @ d65
    sums = (profile.xyz_to_camera(6504) @ dng_color._SRGB_TO_XYZ).sum(axis=1)
    multipliers = 2.0 / sums  # LibRaw's daylight multipliers, any scale
    xyz = profile.raw_output_to_xyz(multipliers) @ (multipliers * camera)
    np.testing.assert_allclose(xyz / xyz[1], d65 / d65[1], rtol=1e-9)
    # unusable multipliers fall back to the ones LibRaw derives from the matrix
    np.testing.assert_allclose(
        profile.raw_output_to_xyz([0, 0, 0]), profile.raw_output_to_xyz(1 / sums)
    )


@pytest.mark.parametrize(("kelvin", "tint"), [(3000, 0.4), (4300, 0.0), (6000, -0.2)])
def test_as_shot_finds_the_light_the_camera_balanced_for(profile, kelvin, tint):
    """The DNG way: the white balance is found with the matrix blended for it."""
    neutral = profile.xyz_to_camera(kelvin) @ dng_color.white_xyz(kelvin, tint)
    found = dng_color.as_shot_white_balance(profile, neutral, white_balance.kelvin_tint_for_xyz)
    assert found[0] == pytest.approx(kelvin, rel=3e-3)
    assert found[1] == pytest.approx(tint, abs=3e-3)
