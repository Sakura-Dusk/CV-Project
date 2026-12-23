"""Tests that do not require downloading the optional LeRobot dataset."""

from __future__ import annotations

import unittest

import numpy as np

from lerobot_pusht_adapter import LeRobotPushTEpisode


class LeRobotPushTAdapterTest(unittest.TestCase):
    def test_state_and_image_scale_to_feedback_canvas(self) -> None:
        episode = LeRobotPushTEpisode(
            episode_index=0,
            states=np.array([[10.0, 20.0, 100.0, 200.0, 0.5]], dtype=np.float32),
            images=[np.zeros((96, 96, 3), dtype=np.uint8)],
        )
        np.testing.assert_allclose(
            episode.state_for_world(1024.0),
            [20.0, 40.0, 200.0, 400.0, 0.5],
        )
        self.assertEqual(episode.image_for_world(1024.0).shape, (192, 192, 3))


if __name__ == "__main__":
    unittest.main()
