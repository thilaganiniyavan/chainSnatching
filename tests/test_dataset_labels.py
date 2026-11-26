"""Tests for folder-based Snatch 1.0 ground-truth labelling."""

import pytest

from src.evaluation.dataset_labels import (
    filter_labelled,
    folder_label,
    is_incident_video,
)

ROOT = "Snatch 1.0/Chain Snatching Videos"


@pytest.mark.parametrize("name", ["s_11.avi", "s_12.avi", "s_15.avi", "s_18.avi", "snatch_like.avi", "10.mp4"])
def test_normal_folder_is_negative_regardless_of_filename(name):
    # Regression: the old heuristic labelled any filename containing "1",
    # "10", "14" or "snatch" as an incident, even inside Normal/.
    assert folder_label(f"{ROOT}/Normal/{name}") == 0
    assert is_incident_video(f"{ROOT}/Normal/{name}") is False


@pytest.mark.parametrize("name", ["1.mp4", "10_0.mp4", "25.mp4", "abc.mp4"])
def test_snatch_theft_folder_is_positive(name):
    assert folder_label(f"{ROOT}/Snatch Theft/{name}") == 1
    assert is_incident_video(f"{ROOT}/Snatch Theft/{name}") is True


def test_windows_paths_and_case_insensitivity():
    assert folder_label(r"C:\data\Snatch 1.0\Chain Snatching Videos\Normal\s_11.avi") == 0
    assert folder_label(r"C:\data\snatch theft\1.mp4") == 1


def test_nearest_ancestor_wins():
    assert folder_label("Snatch Theft/Normal/x.mp4") == 0
    assert folder_label("Normal/Snatch Theft/x.mp4") == 1


@pytest.mark.parametrize(
    "path",
    ["outputs/webcam_recording.mp4", "datasets/new_web_videos/shortened/snatch_1.mp4", "Normal.mp4", "Snatch Theft.mp4"],
)
def test_videos_outside_labelled_folders_are_unlabelled(path):
    assert folder_label(path) is None
    with pytest.raises(ValueError):
        is_incident_video(path)


def test_filter_labelled_drops_unlabelled():
    paths = [f"{ROOT}/Normal/s_11.avi", "outputs/webcam_recording.mp4", f"{ROOT}/Snatch Theft/1.mp4"]
    assert filter_labelled(paths, verbose=False) == [paths[0], paths[2]]
