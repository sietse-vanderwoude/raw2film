"""Per-photo settings files next to the raw files.

A photo's own settings and its favorite status live in a small JSON file beside
it, named after the whole raw file (``L1008318.DNG`` ->
``L1008318.DNG.raw2film.json``). The settings move along when the photo is moved,
renamed together with it or copied to another drive or computer, and two photos
with the same file name never share them.

Only photos with their own settings or a favorite get a file: opening or
browsing a photo writes nothing.
"""

import json
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

SUFFIX = ".raw2film.json"
FORMAT = 1
"""Version of the file layout, for later changes."""


def path_for(photo: str) -> str:
    """Return the sidecar path for a raw file."""
    return photo + SUFFIX


def payload(photo: str, settings: dict, favorite: bool) -> dict | None:
    """Return the sidecar contents for a photo, or None when there is nothing to keep."""
    if not settings and not favorite:
        return None
    return {
        "raw2film_sidecar": FORMAT,
        "file": os.path.basename(photo),
        "favorite": bool(favorite),
        "settings": settings,
    }


def read(photo: str) -> dict | None:
    """Return a photo's sidecar contents, or None if it has none (or it is unreadable)."""
    path = path_for(photo)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        logger.warning("Could not read %s", path, exc_info=True)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("settings", {}), dict):
        logger.warning("Ignoring %s: not a raw2film settings file", path)
        return None
    return {
        "raw2film_sidecar": data.get("raw2film_sidecar", FORMAT),
        "file": data.get("file", os.path.basename(photo)),
        "favorite": bool(data.get("favorite", False)),
        "settings": data.get("settings", {}),
    }


def write(photo: str, contents: dict | None) -> bool:
    """Write (or, for None, remove) a photo's sidecar; return whether that worked.

    Written to a temporary file first and then moved into place, so a crash
    never leaves half a file.
    """
    path = path_for(photo)
    try:
        if contents is None:
            if os.path.exists(path):
                os.remove(path)
            return True
        folder = os.path.dirname(path) or "."
        fd, temporary = tempfile.mkstemp(prefix=".raw2film-", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(contents, f, indent=1, sort_keys=True)
                f.write("\n")
            os.replace(temporary, path)
        except BaseException:
            if os.path.exists(temporary):
                os.remove(temporary)
            raise
    except OSError:
        logger.warning("Could not write %s", path, exc_info=True)
        return False
    return True
