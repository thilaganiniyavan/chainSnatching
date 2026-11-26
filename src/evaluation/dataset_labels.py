"""Single source of truth for Snatch 1.0 video-level ground-truth labels.

Labels come ONLY from the folder a video sits in:

- ``.../Snatch Theft/<video>``  -> 1 (incident / positive)
- ``.../Normal/<video>``        -> 0 (control / negative)

Filenames are never inspected. Videos outside both folders (webcam
recordings, web-scraped clips, ad-hoc test files) are *unlabelled* and must
be excluded from any metric computation rather than guessed.
"""

from __future__ import annotations

from pathlib import PurePath
from typing import Iterable

POSITIVE_FOLDER = "Snatch Theft"
NEGATIVE_FOLDER = "Normal"


def folder_label(video_path: str) -> int | None:
    """Return 1 / 0 from the nearest labelled ancestor folder, or ``None``.

    The nearest ancestor wins, so ``Snatch Theft/Normal/x.mp4`` is negative.
    Matching is case-insensitive and works with both ``/`` and ``\\``.
    """
    parts = PurePath(video_path.replace("\\", "/")).parts[:-1]  # drop filename
    for folder in reversed(parts):
        name = folder.strip().lower()
        if name == POSITIVE_FOLDER.lower():
            return 1
        if name == NEGATIVE_FOLDER.lower():
            return 0
    return None


def is_labelled(video_path: str) -> bool:
    """True if the video sits under a ``Snatch Theft`` or ``Normal`` folder."""
    return folder_label(video_path) is not None


def is_incident_video(video_path: str) -> bool:
    """Return True for ``Snatch Theft`` videos, False for ``Normal`` videos.

    Raises:
        ValueError: if the video is in neither folder. Callers must filter
            with :func:`filter_labelled` first instead of guessing a label.
    """
    label = folder_label(video_path)
    if label is None:
        raise ValueError(
            f"No ground-truth label for '{video_path}': it is not inside a "
            f"'{POSITIVE_FOLDER}' or '{NEGATIVE_FOLDER}' folder."
        )
    return label == 1


def filter_labelled(video_paths: Iterable[str], verbose: bool = True) -> list[str]:
    """Keep only videos with a folder label; report any that are dropped."""
    kept: list[str] = []
    dropped: list[str] = []
    for path in video_paths:
        (kept if is_labelled(path) else dropped).append(path)
    if dropped and verbose:
        print(
            f"[labels] Skipping {len(dropped)} unlabelled video(s) "
            f"(not under '{POSITIVE_FOLDER}' or '{NEGATIVE_FOLDER}'):"
        )
        for path in dropped:
            print(f"  - {path}")
    return kept
