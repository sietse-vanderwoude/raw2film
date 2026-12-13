"""One-at-a-time access to Numba's parallel code.

raw2film runs Numba with its "workqueue" threading layer (set in __main__; the
thread-safe TBB and OpenMP layers are not installed). That layer aborts the whole
program when two threads run ``parallel=True`` code at the same time, as when an
export decodes photos on its own thread while the preview renders. Each parallel
function already uses every core, so taking turns costs no speed.

This covers raw2film's own parallel functions (wrapped with one_at_a_time) and
those of spectral_film_lut (serialize_library, run when this module is
imported). A thread-safe layer (installing TBB) would make the lock unnecessary.
"""

import functools
import importlib
import sys
import threading

LOCK = threading.RLock()

LIBRARY_PARALLEL = {
    "spectral_film_lut.core.utils": (
        "multi_channel_interp",
        "apply_lut_tetrahedral_int",
        "log_clip",
    ),
    "spectral_film_lut.core.xy_lut": ("XYZ_to_xyS", "apply_2d_lut"),
}
"""spectral_film_lut's parallel functions. All are called from plain Python only."""


def one_at_a_time(function):
    """Wrap a function so that only one thread runs it (or another wrapped one) at a time."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with LOCK:
            return function(*args, **kwargs)

    wrapper.one_at_a_time = True
    return wrapper


def serialize_library():
    """Put spectral_film_lut's parallel functions under LOCK, wherever they were imported.

    Replaces them in their own modules (for imports still to come) and in every
    module that already imported them by name. Safe to call more than once.
    """
    wrappers = {}
    for module_name, names in LIBRARY_PARALLEL.items():
        module = importlib.import_module(module_name)
        for name in names:
            original = getattr(module, name)
            if not getattr(original, "one_at_a_time", False):
                wrappers[id(original)] = (original, one_at_a_time(original))
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for key, value in list(namespace.items()):
            found = wrappers.get(id(value))
            if found is not None and found[0] is value:
                setattr(module, key, found[1])


serialize_library()
