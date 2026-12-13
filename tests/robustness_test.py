"""Tests for export robustness."""

import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from raw2film import utils
from raw2film.parallel import one_at_a_time


@pytest.mark.component
def test_one_at_a_time_never_overlaps():
    """Wrapped functions never run at the same time, even when called from many threads."""
    running, overlaps = [0], []

    @one_at_a_time
    def work():
        running[0] += 1
        overlaps.append(running[0] > 1)
        time.sleep(0.01)
        running[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(overlaps) == 8
    assert not any(overlaps)


@pytest.mark.component
def test_noise_reduction_from_two_threads_does_not_abort():
    """Noise reduction on two threads at once (export plus preview) keeps running.

    With Numba's workqueue layer this used to abort the whole program.
    """
    script = textwrap.dedent(
        """
        import os, threading
        os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
        import numpy as np
        from raw2film.denoise import denoise
        img = np.random.default_rng(0).random((600, 400, 3), dtype=np.float32) * 0.3
        def work():
            for _ in range(6):
                denoise(img, luma=5, chroma=5)
        threads = [threading.Thread(target=work) for _ in range(2)]
        [t.start() for t in threads]; [t.join() for t in threads]
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")


class _Database:
    """A lensfun database that knows the camera but not the lens."""

    def find_cameras(self, make, model, loose_search=True):
        return [SimpleNamespace(maker=make, model=model)]

    def find_lenses(self, cam, make, model, loose_search=True):
        return []


@pytest.mark.component
def test_unknown_lens_is_none():
    """A lens lensfun does not know comes back as None, not as an empty list."""
    metadata = {"EXIF:Make": "NIKON CORPORATION", "EXIF:Model": "NIKON D700", "EXIF:LensModel": "?"}
    cam, lens = utils.find_data(metadata, _Database())
    assert cam.model == "NIKON D700"
    assert lens is None


@pytest.mark.component
def test_black_and_white_density_limit_fills_all_channels():
    """Black-and-white stocks (one density limit) upload like colour stocks (three)."""
    from raw2film.gpu_processor import density_limits

    assert density_limits(np.array([2.1])).tolist() == pytest.approx([2.1, 2.1, 2.1])
    assert density_limits(2.1).tolist() == pytest.approx([2.1, 2.1, 2.1])
    assert density_limits([1.0, 2.0, 3.0]).tolist() == [1.0, 2.0, 3.0]


@pytest.mark.component
def test_library_parallel_functions_are_serialized_everywhere():
    """spectral_film_lut's parallel functions run under the lock in every module using them."""
    import importlib

    from raw2film import cpu_processor, parallel, raw_conversion  # noqa: F401

    parallel.serialize_library()
    for module_name in (
        "raw2film.cpu_processor",
        "raw2film.raw_conversion",
        "spectral_film_lut.film_spectral",
        "spectral_film_lut.core.color_processing",
        *parallel.LIBRARY_PARALLEL,
    ):
        module = importlib.import_module(module_name)
        for names in parallel.LIBRARY_PARALLEL.values():
            for name in names:
                if hasattr(module, name):
                    assert getattr(getattr(module, name), "one_at_a_time", False), (
                        module_name,
                        name,
                    )


@pytest.mark.component
def test_library_functions_from_two_threads_do_not_abort():
    """Film LUT work on one thread and noise reduction on another keep running."""
    script = textwrap.dedent(
        """
        import os, threading
        os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
        import numpy as np
        from raw2film.denoise import denoise
        from spectral_film_lut.core.utils import multi_channel_interp
        img = np.random.default_rng(0).random((600, 400, 3), dtype=np.float32) * 0.3
        ramp = np.linspace(0, 3, 512)
        curve = np.vstack((np.linspace(-3, 1, 512), ramp, ramp, ramp)).astype(np.float32)
        def nr():
            for _ in range(6):
                denoise(img, luma=5, chroma=5)
        def film():
            for _ in range(300):
                multi_channel_interp(img, curve)
        threads = [threading.Thread(target=nr), threading.Thread(target=film)]
        [t.start() for t in threads]; [t.join() for t in threads]
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")
