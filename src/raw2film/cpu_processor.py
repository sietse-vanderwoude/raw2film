"""The main CPU processing implementation."""

import numpy as np
from PIL import Image, ImageCms
from spectral_film_lut.config import DEFAULT_DTYPE
from spectral_film_lut.core.color_space import GAMMA_KEYS
from spectral_film_lut.core.utils import create_lut, log_clip, multi_channel_interp
from spectral_film_lut.core.xy_lut import apply_2d_lut
from spectral_film_lut.film_spectral import FilmSpectral
from wgpu import get_default_device

from raw2film import dng_color, effects, neutral
from raw2film.denoise import denoise
from raw2film.effects import add_canvas
from raw2film.raw_conversion import CANVAS_MODES, crop_rotate_zoom, raw_to_linear
from raw2film.utils import (
    apply_lut_tetrahedral,
    load_metadata,
    resolution_scaling,
)


class CpuProcessor:
    """The main CPU processing implementation."""

    def __init__(self, cameras, lenses):  # noqa: D107
        self.device = get_default_device()
        self.queue = self.device.queue

        self.source_resolution = None
        """Size (width, height) of the cropped photo at the raw file's full resolution."""

        # Init textures
        self.tex_input = None
        self.tex_a = None
        self.tex_b = None
        self.tex_output = None

        self.tex_lut_1d = None
        self.tex_lut_1d_adjusted = None
        self.tex_lut_2d = None
        self.tex_lut_3d = None
        self.dye_inhibition_matrix = None
        self.dye_inhibition_active = False
        self.positive_film = False
        self.preserve_colour = False
        self.d_max = None

        # Comparison dicts
        self.image_param_dict = None
        self.input_param_dict = None
        self.dng_profile = None
        self.camera_matrix = None
        self.curve_param_dict = None
        self.output_param_dict = None

        # Init lens correction data
        self.cameras = cameras
        self.lenses = lenses
        self._raw_image_cache = {}

    def load_raw_image_cached(self, src, cam=None, lens=None, half_size: bool = True):
        """Load images and cache previous requests."""
        cache_key = (src, cam, lens, half_size)
        if cache_key not in self._raw_image_cache:
            self._raw_image_cache[cache_key] = self.load_raw_image(src, cam, lens, half_size)
            if len(self._raw_image_cache) > 32:
                del self._raw_image_cache[next(iter(self._raw_image_cache))]
        return self._raw_image_cache[cache_key]

    def load_raw_image(self, src, cam=None, lens=None, half_size: bool = True):
        """Load an image and apply lens correction."""
        image = raw_to_linear(src, half_size=half_size)

        if cam is not None and lens is not None:
            cam = self.cameras[cam]
            lens = self.lenses[lens]

            image = effects.lens_correction(image, load_metadata(src), cam, lens)

        image = image.astype(DEFAULT_DTYPE)

        return image

    def load_image_texture(
        self,
        src: str,
        cam: str | None,
        lens: str | None,
        lens_correction: bool,
        frame_width: int | float,
        frame_height: int | float,
        rotation: float,
        zoom: float,
        rotate_times: int,
        flip: bool,
        resolution: tuple[int, int] | None = None,
        half_size: bool = True,
        cache: bool = True,
        chroma_nr: int = 0,
        max_scale: float | None = None,
        luma_nr: float = 0,
    ) -> tuple[int, int] | None:
        """Process image parameters and upload the result to a CPU texture."""
        new_param_dict = {
            "src": src,
            "cam": cam,
            "lens": lens,
            "lens_correction": lens_correction,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "rotation": rotation,
            "zoom": zoom,
            "rotate_times": rotate_times,
            "flip": flip,
            "resolution": resolution,
            "half_size": half_size,
            "chroma_nr": chroma_nr,
            "luma_nr": luma_nr,
        }

        if new_param_dict == self.image_param_dict:
            return

        self.dng_profile = dng_color.load_profile(src)
        if not lens_correction:
            cam, lens = None, None

        if cache:
            image = self.load_raw_image_cached(src, cam, lens, half_size)
        else:
            image = self.load_raw_image(src, cam, lens, half_size)

        image = crop_rotate_zoom(
            image, frame_width, frame_height, rotation, zoom, rotate_times, flip
        )
        # Size (width, height) of the cropped image at the raw file's full resolution.
        size_factor = 2 if half_size else 1
        self.source_resolution = (image.shape[1] * size_factor, image.shape[0] * size_factor)

        if chroma_nr or luma_nr:
            image = denoise(image, luma_nr, chroma_nr, scale=1 if half_size else 2)

        if resolution is None and max_scale is not None:
            resolution = image.shape[:2]

        orig_resolution = resolution[:]

        if resolution is not None:
            scale = max(resolution) / max(frame_width, frame_height)

            if max_scale is not None and scale > max_scale:
                scale_factor = max_scale / scale
                resolution = [round(x * scale_factor) for x in resolution]

            image = resolution_scaling(image, resolution)

        self.tex_input = np.ascontiguousarray(image)

        self.image_param_dict = new_param_dict

        return orig_resolution

    def load_input_lut(
        self,
        negative_film: FilmSpectral,
        exp_kelvin: float | int,
        tint: float | int,
        exp_comp: float | int,
    ):
        """Create the 2D input LUT."""
        new_param_dict = {
            "negative_film": negative_film.name,
            "exp_kelvin": exp_kelvin,
            "tint": tint,
            "exp_comp": exp_comp,
            "dng_profile": self._dng_profile_key(),
        }

        if new_param_dict == self.input_param_dict:
            return

        input_lut = negative_film.get_input_lut(exp_kelvin, tint, exp_comp)
        self.camera_matrix = dng_color.correction(self.dng_profile, exp_kelvin, tint)

        self.tex_lut_2d = input_lut

        self.input_param_dict = new_param_dict

    def load_density_curve_and_masking(
        self,
        negative_film: FilmSpectral,
        push_pull: float | int,
        color_masking: float | None = None,
        dye_inhibition: float | None = None,
    ):
        """Create the 1D LUT for the film density curve."""
        new_param_dict = {
            "negative_film": negative_film.name,
            "push_pull": push_pull,
            "color_masking": color_masking,
            "dye_inhibition": dye_inhibition,
        }

        if new_param_dict == self.curve_param_dict:
            return

        self.dye_inhibition_active = (
            dye_inhibition not in (None, 0)
            and negative_film.density_measure != "bw"
            and negative_film.stage == "camera"
        )
        self.dye_inhibition_matrix = (
            negative_film.get_dye_inhibition_matrix(dye_inhibition)
            if self.dye_inhibition_active
            else np.zeros((3, 3), dtype=DEFAULT_DTYPE)
        )
        density_curve = negative_film.get_density_curve(
            push_pull=push_pull,
            color_masking=color_masking,
            dye_inhibition=dye_inhibition,
        )
        self.tex_lut_1d = density_curve
        self.tex_lut_1d_adjusted = (
            negative_film._adjust_density_curve(density_curve, self.dye_inhibition_matrix)
            if self.dye_inhibition_active
            else density_curve
        )
        self.positive_film = negative_film.film_type == "positive"
        self.d_max = negative_film.d_max
        self.preserve_colour = False

        self.curve_param_dict = new_param_dict

    def load_output_lut(
        self,
        negative_film: FilmSpectral,
        print_film: FilmSpectral | None = None,
        red_light: float = 0.0,
        green_light: float = 0.0,
        blue_light: float = 0.0,
        projector_kelvin: int = 6500,
        shadow_comp: float = 0.0,
        sat_adjust: float = 1.0,
        gamma_func: GAMMA_KEYS = "sRGB",
        inversion_gamma: float = 4.0,
        idealized_curve: bool = False,
        inversion: bool = False,
        white_balance: bool = False,
        white_clip: bool = False,
        icc_transform=None,
        color_masking: float | None = None,
        dye_inhibition: float | None = None,
    ):
        """Create the output 3D LUT."""
        new_param_dict = {
            "negative_film": negative_film.name,
            "print_film": print_film.name if print_film is not None else None,
            "red_light": red_light,
            "green_light": green_light,
            "blue_light": blue_light,
            "projector_kelvin": projector_kelvin,
            "shadow_comp": shadow_comp,
            "sat_adjust": sat_adjust,
            "gamma_func": gamma_func,
            "inversion_gamma": inversion_gamma,
            "idealized_curve": idealized_curve,
            "inversion": inversion,
            "white_balance": white_balance,
            "white_clip": white_clip,
            "icc_transform": icc_transform,
            "color_masking": color_masking,
            "dye_inhibition": dye_inhibition,
        }

        if new_param_dict == self.output_param_dict:
            return

        lut = create_lut(
            negative_film,
            print_film,
            mode="print",
            input_colorspace=None,
            adx_coding=False,
            cube=False,
            red_light=red_light,
            green_light=green_light,
            blue_light=blue_light,
            projector_kelvin=projector_kelvin,
            shadow_comp=shadow_comp,
            sat_adjust=sat_adjust,
            gamma_func=gamma_func,
            inversion_gamma=inversion_gamma,
            idealized_curve=idealized_curve,
            inversion=inversion,
            white_balance=white_balance,
            white_clip=white_clip,
            linear_scaling=4.0,
            color_masking=color_masking,
            dye_inhibition=dye_inhibition,
        )

        if icc_transform is not None:
            lut = (lut * 255).astype(np.uint8)
            lut_shape = lut.shape
            lut = lut.reshape(lut_shape[0], -1, lut_shape[-1])
            lut = Image.fromarray(lut)
            ImageCms.applyTransform(lut, icc_transform, inPlace=True)
            lut = np.array(lut, np.uint8)
            lut = lut.reshape(lut_shape)
            lut = (lut / 255.0).astype(np.float32)

        self.tex_lut_3d = lut

        self.output_param_dict = new_param_dict

    def process(
        self,
        src: str,
        negative_film: FilmSpectral,
        grain_size: float,
        grain_sigma: float,
        lens_correction: bool = True,
        print_film: FilmSpectral | None = None,
        exp_comp: float = 0.0,
        red_light: float = 0.0,
        green_light: float = 0.0,
        blue_light: float = 0.0,
        projector_kelvin: int = 6500,
        shadow_comp: float = 0.0,
        sat_adjust: float = 1.0,
        gamma_func: GAMMA_KEYS = "sRGB",
        exp_kelvin: int = 6500,
        tint: float = 0.0,
        inversion_gamma: float = 4.0,
        idealized_curve: bool = False,
        inversion: bool = False,
        push_pull: float = 0.0,
        white_balance: bool = False,
        white_clip: bool = False,
        icc_transform=None,
        resolution: tuple[int, int] | None = None,
        frame_width: int | float = 36,
        frame_height: int | float = 24,
        rotation: float = 0.0,
        zoom: float = 1.0,
        rotate_times: int = 0,
        flip: bool = False,
        cam: str | None = None,
        lens: str | None = None,
        canvas_mode: CANVAS_MODES = "No",
        canvas_scale: float = 1.0,
        canvas_ratio: float = 1.0,
        halation_intensity: float = 1.0,
        halation: bool = True,
        halation_size: float = 1.0,
        halation_green_factor: float = 0.4,
        sharpness: bool = True,
        sharpening_strength: float = 0.0,
        sharpening_sigma: float = 1.0,
        chroma_nr: int = 0,
        grain: int = 2,
        highlight_burn: float = 0.0,
        burn_scale: float = 50.0,
        half_size: bool = True,
        cache: bool = True,
        color_masking: float | None = None,
        dye_inhibition: float | None = None,
        max_scale: float | None = 400.0,
        grain_intensity: float = 1.0,
        film_look: bool = True,
        camera_curve: tuple | None = None,
        luma_nr: float = 0,
        **_,
    ):
        """Load and process an image (``film_look=False``: neutral conversion)."""
        # Update textures
        resolution = self.load_image_texture(
            src,
            cam,
            lens,
            lens_correction,
            frame_width,
            frame_height,
            rotation,
            zoom,
            rotate_times,
            flip,
            resolution,
            half_size,
            cache,
            chroma_nr,
            max_scale,
            luma_nr=luma_nr,
        )
        if not film_look:
            # Neutral conversion: same LUT stages, no film effects.
            self.load_neutral_luts(
                exp_kelvin, tint, exp_comp, gamma_func, icc_transform, camera_curve
            )
            halation = highlight_burn = sharpness = grain = False
        else:
            self._load_film_luts(
                negative_film,
                print_film,
                exp_kelvin,
                tint,
                exp_comp,
                push_pull,
                red_light,
                green_light,
                blue_light,
                projector_kelvin,
                shadow_comp,
                sat_adjust,
                gamma_func,
                inversion_gamma,
                idealized_curve,
                inversion,
                white_balance,
                white_clip,
                icc_transform,
                color_masking,
                dye_inhibition,
            )
        return self._run_stages(
            negative_film,
            frame_width,
            frame_height,
            halation,
            halation_size,
            halation_green_factor,
            halation_intensity,
            highlight_burn,
            burn_scale,
            sharpness,
            sharpening_strength,
            sharpening_sigma,
            grain,
            grain_size,
            grain_sigma,
            grain_intensity,
            canvas_mode,
            canvas_scale,
            canvas_ratio,
            resolution,
        )

    def _dng_profile_key(self):
        profile = getattr(self, "dng_profile", None)
        return None if profile is None else profile.key

    def load_neutral_luts(
        self, exp_kelvin, tint, exp_comp, gamma_func, icc_transform, camera_curve=None
    ):
        """Load the three LUT stages for the neutral (no film look) conversion."""
        input_params = {
            "neutral": True,
            "exp_kelvin": exp_kelvin,
            "tint": tint,
            "exp_comp": exp_comp,
            "dng_profile": self._dng_profile_key(),
        }
        if input_params != self.input_param_dict:
            self.tex_lut_2d = neutral.input_lut(exp_kelvin, tint, exp_comp)
            self.camera_matrix = dng_color.correction(self.dng_profile, exp_kelvin, tint)
            self.input_param_dict = input_params

        curve_params = {
            "neutral": True,
            "gamma_func": gamma_func,
            "camera_curve": camera_curve,
            "preserve_colour": neutral.PRESERVE_COLOUR,
        }
        if self.curve_param_dict != curve_params:
            self.dye_inhibition_active = False
            self.dye_inhibition_matrix = np.zeros((3, 3), dtype=DEFAULT_DTYPE)
            if neutral.PRESERVE_COLOUR:
                self.tex_lut_1d, self.tex_lut_1d_adjusted = neutral.ratio_curves(
                    camera_curve, gamma_func
                )
            else:
                curve = neutral.density_curve(camera_curve, gamma_func)
                self.tex_lut_1d = self.tex_lut_1d_adjusted = curve
            self.preserve_colour = neutral.PRESERVE_COLOUR
            self.positive_film = False
            self.curve_param_dict = curve_params

        output_params = {
            "neutral": True,
            "icc_transform": icc_transform,
        }
        if output_params != self.output_param_dict:
            self.tex_lut_3d = neutral.output_lut(icc_transform)
            self.output_param_dict = output_params

    def _load_film_luts(
        self,
        negative_film,
        print_film,
        exp_kelvin,
        tint,
        exp_comp,
        push_pull,
        red_light,
        green_light,
        blue_light,
        projector_kelvin,
        shadow_comp,
        sat_adjust,
        gamma_func,
        inversion_gamma,
        idealized_curve,
        inversion,
        white_balance,
        white_clip,
        icc_transform,
        color_masking,
        dye_inhibition,
    ):
        """Load the three LUT stages for the film look."""
        self.load_input_lut(negative_film, exp_kelvin, tint, exp_comp)
        self.load_density_curve_and_masking(negative_film, push_pull, color_masking, dye_inhibition)
        self.load_output_lut(
            negative_film,
            print_film,
            red_light,
            green_light,
            blue_light,
            projector_kelvin,
            shadow_comp,
            sat_adjust,
            gamma_func,
            inversion_gamma,
            idealized_curve,
            inversion,
            white_balance,
            white_clip,
            icc_transform,
            color_masking,
            dye_inhibition,
        )

    def _run_stages(
        self,
        negative_film,
        frame_width,
        frame_height,
        halation,
        halation_size,
        halation_green_factor,
        halation_intensity,
        highlight_burn,
        burn_scale,
        sharpness,
        sharpening_strength,
        sharpening_sigma,
        grain,
        grain_size,
        grain_sigma,
        grain_intensity,
        canvas_mode,
        canvas_scale,
        canvas_ratio,
        resolution,
    ):
        """Run the processing stages with the LUTs that are loaded."""
        image = self.tex_input
        if self.camera_matrix is not None:
            image = image @ self.camera_matrix.T.astype(image.dtype)
        image = apply_2d_lut(image, self.tex_lut_2d)

        scale = max(image.shape) / max(frame_width, frame_height)  # pixels per mm

        if halation:
            image = effects.halation(
                image,
                scale,
                halation_size=halation_size,
                halation_green_factor=halation_green_factor,
                halation_intensity=halation_intensity,
                bw=negative_film.density_measure == "bw",
            )

        log_clip(image)

        if highlight_burn:
            image = effects.burn(image, negative_film, highlight_burn, burn_scale)

        if self.dye_inhibition_active:
            initial_density = multi_channel_interp(image, self.tex_lut_1d)
            if self.positive_film:
                inhibition_source = np.clip(self.d_max - initial_density, 0.0, None)
            else:
                inhibition_source = np.clip(initial_density, 0.0, None)
            adjusted_exposure = image - inhibition_source @ self.dye_inhibition_matrix.T
            image = multi_channel_interp(adjusted_exposure, self.tex_lut_1d_adjusted)
        elif self.preserve_colour:
            image = neutral.apply_ratio_curves(image, self.tex_lut_1d, self.tex_lut_1d_adjusted)
        else:
            image = multi_channel_interp(image, self.tex_lut_1d)

        if sharpness and negative_film.mtf is not None:
            image = effects.film_sharpness(
                image, negative_film, scale, sharpening_strength, sharpening_sigma
            )

        if grain and negative_film.rms_density is not None:
            image = effects.apply_grain(
                image,
                negative_film,
                scale,
                grain_size_mm=grain_size / 1000,
                grain_sigma=grain_sigma,
                bw_grain=grain == 1,
                adx=False,
                grain_intensity=grain_intensity,
            )
            image = np.clip(image, 0, None)

        image = apply_lut_tetrahedral(image, self.tex_lut_3d, 0.25)

        image = (image * (2**8 - 1)).astype(np.uint8)

        image = add_canvas(image, canvas_mode, canvas_scale, canvas_ratio)

        if resolution is not None:
            image = resolution_scaling(image, resolution)

        return image
