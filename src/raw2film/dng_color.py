"""Camera colour: the file's colour matrices, and white balance on the camera channels.

A DNG holds two colour matrices, each measured under one light (usually
tungsten and daylight). As the DNG standard does, they are interpolated by the
photo's white balance, so a photo lit by tungsten is converted with (mostly)
the tungsten matrix. Other raw files have one matrix (LibRaw's for the camera).

The white balance is applied to the camera channels before the matrix, as
cameras, dcraw and ART do: that keeps warm light from looking oversaturated,
which a white balance applied afterwards (in XYZ) does.

LibRaw only ever uses one matrix and decodes with daylight white balance, so:

1. ``decode_matrix`` turns the decoded camera values into XYZ with the matrix
   for 6504 K, as LibRaw would. The decoded image (and everything computed from
   it: auto exposure, camera matching) does not depend on the white balance.
2. ``correction`` is a 3x3 matrix from that XYZ to the XYZ this module's
   conversion gives for the chosen white balance. The input LUT stage applies
   it, so it follows the Kelvin and Tint sliders without decoding the photo
   again. (It is applied to the pixels just before the 2D LUT, not folded
   into the LUT: the film LUTs are too coarse to be resampled without loss.)
"""

import logging
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from spectral_film_lut.core.color_processing import CCT_to_XYZ

logger = logging.getLogger(__name__)

ILLUMINANT_KELVIN = {
    1: 5500.0,  # daylight
    2: 4150.0,  # fluorescent
    3: 2856.0,  # tungsten
    4: 5500.0,  # flash
    9: 5500.0,  # fine weather
    10: 6500.0,  # cloudy
    11: 7500.0,  # shade
    12: 6430.0,  # daylight fluorescent
    13: 5000.0,  # day white fluorescent
    14: 4150.0,  # cool white fluorescent
    15: 3450.0,  # white fluorescent
    16: 2940.0,  # warm white fluorescent
    17: 2856.0,  # standard light A
    18: 4874.0,  # standard light B
    19: 6774.0,  # standard light C
    20: 5503.0,  # D55
    21: 6504.0,  # D65
    22: 7504.0,  # D75
    23: 5003.0,  # D50
    24: 3200.0,  # ISO studio tungsten
}
"""Colour temperature of the EXIF light sources (as the DNG SDK uses them)."""

REFERENCE_KELVIN = 6504.0
"""White balance whose matrix the decode uses (LibRaw's choice: daylight)."""

_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
"""sRGB (D65) -> XYZ, as LibRaw uses it."""

_BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)

_TAGS = (
    "ColorMatrix1",
    "ColorMatrix2",
    "CalibrationIlluminant1",
    "CalibrationIlluminant2",
    "ForwardMatrix1",
    "ForwardMatrix2",
    "CameraCalibration1",
    "CameraCalibration2",
    "AnalogBalance",
    "AsShotNeutral",
)


@dataclass(frozen=True, eq=False)
class DngProfile:
    """A DNG's colour data, ordered so index 0 is the lower colour temperature."""

    key: tuple
    """(path, modification time): identifies the profile in parameter dicts."""
    kelvin: tuple[float, float]
    color_matrices: np.ndarray
    """XYZ -> camera, shape (2, 3, 3)."""
    calibrations: np.ndarray
    """Per-camera calibration (CameraCalibration1/2), shape (2, 3, 3)."""
    analog_balance: np.ndarray
    forward_matrices: np.ndarray | None
    """White-balanced camera -> XYZ (D50), shape (2, 3, 3), when the file has them."""
    as_shot_neutral: np.ndarray | None

    def weight(self, kelvin: float) -> float:
        """Share of the low-temperature matrix at a white balance (DNG standard)."""
        low, high = self.kelvin
        if kelvin <= low:
            return 1.0
        if kelvin >= high:
            return 0.0
        return (1.0 / kelvin - 1.0 / high) / (1.0 / low - 1.0 / high)

    def _blend(self, matrices: np.ndarray, kelvin: float) -> np.ndarray:
        g = self.weight(kelvin)
        return g * matrices[0] + (1.0 - g) * matrices[1]

    def xyz_to_camera(self, kelvin: float) -> np.ndarray:
        """XYZ -> camera at a white balance: AnalogBalance x CameraCalibration x ColorMatrix."""
        calibration = np.diag(self.analog_balance) @ self._blend(self.calibrations, kelvin)
        return calibration @ self._blend(self.color_matrices, kelvin)

    @property
    def decode_matrix(self) -> np.ndarray:
        """Native camera values -> the decoded XYZ.

        Built like LibRaw builds its conversion (via sRGB primaries, rows
        normalised so that daylight white decodes to D65 white), from the
        matrix for REFERENCE_KELVIN. The scale is arbitrary.
        """
        cam_rgb, sums = _normalised_camera_rgb(self.xyz_to_camera(REFERENCE_KELVIN))
        return _SRGB_TO_XYZ @ np.linalg.pinv(cam_rgb) @ np.diag(1.0 / sums)

    def raw_output_to_xyz(self, multipliers) -> np.ndarray:
        """LibRaw's raw-colour output -> XYZ, with the matrix for REFERENCE_KELVIN.

        See ``raw_output_to_xyz`` (the module function).
        """
        return raw_output_to_xyz(self.xyz_to_camera(REFERENCE_KELVIN), multipliers)


def raw_output_to_xyz(xyz_to_camera, multipliers) -> np.ndarray:
    """LibRaw's raw-colour output (scaled by the white balance ``multipliers``) -> XYZ.

    The result is what LibRaw's own XYZ output with its daylight multipliers
    would be (built the way LibRaw builds it from ``xyz_to_camera``), whatever
    multipliers were applied: dividing them out first undoes that white
    balance. The overall scale is arbitrary (auto exposure follows).
    """
    cam_rgb, sums = _normalised_camera_rgb(np.asarray(xyz_to_camera, dtype=np.float64)[:3])
    multipliers = np.asarray(multipliers, dtype=np.float64)[:3]
    if not (np.isfinite(multipliers).all() and (multipliers > 0).all()):
        multipliers = 1.0 / sums  # what LibRaw derives from the matrix
    level = np.median(multipliers * sums)  # LibRaw's daylight multipliers are 1 / sums
    return _SRGB_TO_XYZ @ np.linalg.pinv(cam_rgb) @ np.diag(level / (multipliers * sums))


def _normalised_camera_rgb(xyz_to_camera: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam_rgb = xyz_to_camera @ _SRGB_TO_XYZ
    sums = cam_rgb.sum(axis=1)
    return cam_rgb / sums[:, None], sums


def _matrix(value, size=9) -> np.ndarray | None:
    try:
        numbers = np.array([float(x) for x in str(value).split()], dtype=np.float64)
    except ValueError:
        return None
    if numbers.size != size or not np.isfinite(numbers).all():
        return None
    return numbers.reshape(3, 3) if size == 9 else numbers


def profile_from_metadata(metadata: dict, key=None) -> DngProfile | None:
    """Build a DngProfile from exiftool metadata (``-n``), or None if it has no two matrices."""
    tags = {}
    for name, value in metadata.items():
        tags.setdefault(name.split(":")[-1], value)
    cm1, cm2 = _matrix(tags.get("ColorMatrix1")), _matrix(tags.get("ColorMatrix2"))
    if cm1 is None or cm2 is None:
        return None
    try:
        kelvin = [ILLUMINANT_KELVIN[int(tags.get(f"CalibrationIlluminant{i}"))] for i in (1, 2)]
    except (KeyError, TypeError, ValueError):
        return None  # unknown or custom illuminant
    if abs(kelvin[0] - kelvin[1]) < 1.0:
        return None  # nothing to blend
    identity = np.eye(3)
    calibrations = [_matrix(tags.get(f"CameraCalibration{i}")) for i in (1, 2)]
    calibrations = [identity if c is None else c for c in calibrations]
    forward = [_matrix(tags.get(f"ForwardMatrix{i}")) for i in (1, 2)]
    analog = _matrix(tags.get("AnalogBalance"), size=3)
    neutral = _matrix(tags.get("AsShotNeutral"), size=3)
    order = [0, 1] if kelvin[0] < kelvin[1] else [1, 0]
    color_matrices = np.array([cm1, cm2])[order]
    if any(np.linalg.matrix_rank(m) < 3 for m in color_matrices):
        return None
    return DngProfile(
        key=key,
        kelvin=(kelvin[order[0]], kelvin[order[1]]),
        color_matrices=color_matrices,
        calibrations=np.array(calibrations)[order],
        analog_balance=np.ones(3) if analog is None or (analog <= 0).any() else analog,
        forward_matrices=None if any(f is None for f in forward) else np.array(forward)[order],
        as_shot_neutral=None if neutral is None or (neutral <= 0).any() else neutral,
    )


@lru_cache(maxsize=512)
def _load_cached(path: str, mtime: float) -> DngProfile | None:
    import exiftool

    with exiftool.ExifToolHelper() as et:
        metadata = et.get_metadata(path, [f"-{tag}" for tag in _TAGS])[0]
    return profile_from_metadata(metadata, key=(path, mtime))


@lru_cache(maxsize=512)
def _libraw_profile_cached(path: str, mtime: float) -> DngProfile | None:
    import rawpy

    with rawpy.imread(path) as raw:
        xyz_to_camera = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)[:3]
    if not np.isfinite(xyz_to_camera).all() or np.linalg.matrix_rank(xyz_to_camera) < 3:
        return None
    return single_matrix_profile(xyz_to_camera, key=(path, mtime))


def single_matrix_profile(xyz_to_camera, key=None) -> DngProfile:
    """Make a profile with one colour matrix (LibRaw's, for raw files other than DNG)."""
    matrix = np.asarray(xyz_to_camera, dtype=np.float64)
    return DngProfile(
        key=key,
        kelvin=(REFERENCE_KELVIN, REFERENCE_KELVIN),
        color_matrices=np.array([matrix, matrix]),
        calibrations=np.array([np.eye(3), np.eye(3)]),
        analog_balance=np.ones(3),
        forward_matrices=None,
        as_shot_neutral=None,
    )


def load_profile(path) -> DngProfile | None:
    """Read the colour profile of a raw file; None if it has no usable colour matrix.

    A DNG with two colour matrices gets them (blended by white balance); other
    raw files get LibRaw's matrix for the camera.
    """
    if path is None:
        return None
    path = str(path)
    try:
        mtime = os.path.getmtime(path)
        profile = _load_cached(path, mtime) if path.lower().endswith(".dng") else None
        return profile if profile is not None else _libraw_profile_cached(path, mtime)
    except Exception:
        logger.warning("Could not read the colour data of %s", path, exc_info=True)
        return None


def _bradford(source_white: np.ndarray, target_white: np.ndarray) -> np.ndarray:
    source = _BRADFORD @ source_white
    target = _BRADFORD @ target_white
    return np.linalg.inv(_BRADFORD) @ np.diag(target / source) @ _BRADFORD


def white_xyz(kelvin: float, tint: float) -> np.ndarray:
    """XYZ (Y = 1) of raw2film's white at a Kelvin/Tint (same grey as the LUT stages)."""
    grey = np.asarray(CCT_to_XYZ(kelvin, 0.18, tint), dtype=np.float64).reshape(3)
    return grey / grey[1]


def _forward_matrix(xyz_to_camera: np.ndarray) -> np.ndarray:
    """White-balanced camera values -> XYZ, taking (1, 1, 1) to D65 white.

    Built the way LibRaw (dcraw, ART) builds its camera conversion: the rows of
    the camera matrix normalised so that a neutral camera value lands on white.
    """
    cam_rgb, _sums = _normalised_camera_rgb(xyz_to_camera)
    return _SRGB_TO_XYZ @ np.linalg.pinv(cam_rgb)


def camera_to_xyz(profile: DngProfile, kelvin: float, tint: float) -> np.ndarray:
    """Native camera values -> scene XYZ for a white balance.

    The white balance is applied to the camera channels, as cameras, dcraw and
    ART do (and the DNG standard with forward matrices): each channel is divided
    by its value for the white, then the white-balanced values are converted
    with a forward matrix (the file's, or one made from the colour matrix,
    both blended for the white balance). That puts the white on D65 (D50 for
    the standard's forward matrices); here it is adapted back to the scene's
    white, because raw2film's own stage adapts from the scene white afterwards
    (so the white is exactly where the Kelvin and Tint put it).
    """
    white = white_xyz(kelvin, tint)
    xyz_to_camera = profile.xyz_to_camera(kelvin)
    calibration = np.diag(profile.analog_balance) @ profile._blend(profile.calibrations, kelvin)
    neutral = xyz_to_camera @ white
    if profile.forward_matrices is None:
        forward = _forward_matrix(xyz_to_camera)
        to_adapted = forward @ np.diag(1.0 / neutral)
    else:
        reference_neutral = np.linalg.solve(calibration, neutral)
        forward = profile._blend(profile.forward_matrices, kelvin)
        to_adapted = forward @ np.diag(1.0 / reference_neutral) @ np.linalg.inv(calibration)
    # Adapt from the white the forward matrix gives (D65, or D50 for the
    # standard's), so a slightly-off matrix still keeps white.
    return _bradford(forward @ np.ones(3), white) @ to_adapted


@lru_cache(maxsize=256)
def _correction_cached(profile: DngProfile, kelvin: float, tint: float) -> np.ndarray:
    decode = profile.decode_matrix
    dng = camera_to_xyz(profile, kelvin, tint)
    correction = dng @ np.linalg.inv(decode)
    # Keep the brightness of the white: grey stays where exposure put it.
    white = white_xyz(kelvin, tint)
    decoded_white = decode @ (profile.xyz_to_camera(kelvin) @ white)
    correction *= decoded_white[1] / (correction @ decoded_white)[1]
    correction.setflags(write=False)
    return correction


def correction(profile: DngProfile | None, kelvin: float, tint: float) -> np.ndarray | None:
    """3x3 matrix from the decoded XYZ to the DNG standard's XYZ at a white balance."""
    if profile is None:
        return None
    return _correction_cached(profile, float(kelvin), float(tint))


def as_shot_white_balance(profile: DngProfile, camera_neutral: np.ndarray, solve) -> tuple:
    """Find the as-shot (Kelvin, Tint) by the DNG standard: iterate matrix and white balance.

    ``camera_neutral`` is the camera's raw value of white (AsShotNeutral);
    ``solve`` maps XYZ to the nearest (Kelvin, Tint).
    """
    neutral = np.asarray(camera_neutral, dtype=np.float64)
    kelvin, tint = 5000.0, 0.0
    for _ in range(12):
        previous = kelvin
        kelvin, tint = solve(np.linalg.solve(profile.xyz_to_camera(kelvin), neutral))
        if abs(kelvin - previous) < 1.0:
            break
    return kelvin, tint
