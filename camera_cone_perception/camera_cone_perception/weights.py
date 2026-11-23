"""Locate the YOLO weights file."""

import os
from pathlib import Path
from typing import List, Optional

PACKAGE_NAME = 'camera_cone_perception'
DEFAULT_WEIGHTS_FILE = 'yolov11_nano.pt'
ENV_VAR = 'CONE_DETECTOR_WEIGHTS'


def _share_dir() -> Optional[Path]:
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(PACKAGE_NAME))
    except Exception:  # package not installed (e.g. running unit tests from source)
        return None


def candidate_paths(filename: str = DEFAULT_WEIGHTS_FILE) -> List[Path]:
    """Default search order when no explicit path is given."""
    candidates: List[Path] = []
    share = _share_dir()
    if share is not None:
        # Installed by setup.py from the repository root.
        candidates.append(share / 'weights' / filename)
    # Running from a source checkout / symlink install: walk up to the repo root.
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / filename)
    return candidates


def resolve_weights_path(explicit: str = '', filename: str = DEFAULT_WEIGHTS_FILE) -> Path:
    """Return the weights path.

    Order: explicit parameter > $CONE_DETECTOR_WEIGHTS > installed share dir >
    repository root found by walking up from this file.
    """
    for value, origin in ((explicit, 'parameter weights_path'),
                          (os.environ.get(ENV_VAR, ''), f'${ENV_VAR}')):
        if value:
            path = Path(os.path.expanduser(value))
            if not path.is_file():
                raise FileNotFoundError(f'{origin} points to a missing file: {path}')
            return path

    tried = candidate_paths(filename)
    for path in tried:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f'Could not find {filename}. Put it in the repository root and rebuild, '
        f'set the weights_path parameter or ${ENV_VAR}. Tried: '
        + ', '.join(str(p) for p in tried))
