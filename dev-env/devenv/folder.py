"""The state directory: its logs may hold more than we show, so it is the owner's alone."""

from __future__ import annotations

import os
from pathlib import Path


def private_folder(path: Path) -> None:
    """Creates it, and each missing folder above it, with mode 0700. One that exists keeps its own."""
    if path.is_dir():
        return
    private_folder(path.parent)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:  # by another call a moment ago
        if not os.path.isdir(path):
            raise
