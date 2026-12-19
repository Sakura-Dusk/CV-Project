"""Automatic feedback runs must record both the scored plan and the outcome."""

from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import torch

import pusht_flow_contact_viz as viz


def test_auto_record_is_opt_in(monkeypatch):
    monkeypatch.setattr("sys.argv", ["viz"])
    manual = viz.parse_args()
    assert manual.video is None and not manual.auto_replan
    monkeypatch.setattr("sys.argv", ["viz", "--auto-record", "--seed", "23"])
    auto = viz.parse_args()
    assert auto.auto_replan and auto.video_fps == 60
    assert auto.video.parent == Path("outputs")
    assert auto.video.match("pusht_normal_seed23_*.mp4")


def test_auto_record_writes_preview_and_stopped_result(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    video = tmp_path / "recording.mp4"
    monkeypatch.setattr("sys.argv", [
        "viz", "--headless", "--auto-record", "--video", str(video),
        "--video-fps", "4", "--flow-planner", "linear", "--push-backend", "force",
        "--force-speed-pixels", "0",
    ])
    args = viz.parse_args()
    points = np.array([[-15., 45.], [15., 45.]], dtype=np.float32)
    model = Mock(return_value={"contact_score": torch.tensor([[0.1, 0.9]])})

    # Mark the actual heatmap to detect recording before overlays are drawn.
    original = viz.draw_heatmap

    def marked_heatmap(surface, *a, **kw):
        original(surface, *a, **kw)
        surface.fill((255, 0, 0), (20, 80, 50, 50))

    monkeypatch.setattr(viz, "draw_heatmap", marked_heatmap)
    viz.run_feedback_viewer(
        args, model, 0, points, np.array([[-1., 0.], [1., 0.]], dtype=np.float32),
        np.zeros(2), np.ones(2, dtype=bool), points, torch.device("cpu"),
    )
    reader = cv2.VideoCapture(str(video))
    try:
        assert reader.get(cv2.CAP_PROP_FPS) == 4
        assert reader.get(cv2.CAP_PROP_FRAME_COUNT) == 14
        for i in range(14):
            ok, frame = reader.read()
            assert ok
            assert (int(frame[100, 40, 0]) < 50) == (i < 6)
    finally:
        reader.release()
