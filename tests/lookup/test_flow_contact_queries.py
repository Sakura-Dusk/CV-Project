"""Checks for clean-query generation using an explicitly synthetic rigid-body bank."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archive.lookup.flow_contact_queries import (  # noqa: E402
    generate_clean_queries,
    rigid_flow,
    score_flows,
    target_poses,
)


def rotation(angle):
    return np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float64,
    )


def synthetic_bank(directory):
    """Save 64 synthetic responses, not simulator measurements or training data."""
    directory.mkdir(parents=True)
    vertices = np.array(
        [[-60, 0], [60, 0], [60, 30], [15, 30],
         [15, 120], [-15, 120], [-15, 30], [-60, 30]],
        dtype=np.float64,
    )
    following = np.roll(vertices, -1, axis=0)
    lengths = np.linalg.norm(following - vertices, axis=1)
    starts = np.r_[0.0, np.cumsum(lengths)]
    arc = (np.arange(128) + 0.5) * starts[-1] / 128
    edge = np.searchsorted(starts[1:], arc, side="right")
    fraction = (arc - starts[edge]) / lengths[edge]
    local_points = vertices[edge] + fraction[:, None] * (following - vertices)[edge]
    initial_pose = np.array([24.0, -31.0, 0.43])
    initial_points = local_points @ rotation(initial_pose[2]).T + initial_pose[:2]
    center = initial_points.mean(axis=0)
    phase = 2 * np.pi * (np.arange(64) + 0.25) / 64
    end_poses = np.column_stack(
        [initial_pose[0] + 8 * np.cos(phase),
         initial_pose[1] + 6 * np.sin(phase),
         initial_pose[2] + 0.12 * np.sin(2 * phase)]
    )
    endpoints = np.array(
        [local_points @ rotation(pose[2]).T + pose[:2] for pose in end_poses]
    )
    flow_exec = endpoints - initial_points
    length_scale = np.linalg.norm(np.ptp(vertices, axis=0))
    np.savez_compressed(
        directory / "geometry.npz",
        initial_points=initial_points,
        initial_pose=initial_pose,
        center=center,
        length_scale=length_scale,
    )
    np.savez_compressed(
        directory / "response_bank.npz",
        flow_exec=flow_exec,
        end_poses=end_poses,
        observed_mask=np.ones(64, dtype=bool),
        numeric_valid_mask=np.ones(64, dtype=bool),
        contact_success=np.ones(64, dtype=bool),
        flow_hold=np.zeros_like(initial_points),
    )
    return initial_points, initial_pose, center, local_points, flow_exec, length_scale


class RigidFlowTests(unittest.TestCase):
    def test_flow_and_target_pose_agree_for_offset_origin_and_initial_rotation(self):
        # The local origin and material-point center deliberately differ.
        local = np.array([[-4.0, 2.0], [7.0, 1.0], [3.0, 10.0], [-2.0, 6.0]])
        initial_pose = np.array([21.0, -17.0, 0.71])
        points = local @ rotation(initial_pose[2]).T + initial_pose[:2]
        center = points.mean(axis=0)
        translation = np.array([[0.0, 0.0], [1.5, -3.0], [-2.0, 4.0]])
        angle = np.array([0.0, 0.2, -0.9])
        flow = rigid_flow(points, translation, angle)
        poses = target_poses(initial_pose, center, translation, angle)

        self.assertEqual(flow.shape, (3, 4, 2))
        self.assertEqual(poses.shape, (3, 3))
        reconstructed = np.array(
            [local @ rotation(pose[2]).T + pose[:2] for pose in poses]
        )
        np.testing.assert_allclose(reconstructed - points, flow, atol=1e-12)
        np.testing.assert_allclose(flow.mean(axis=1), translation, atol=1e-12)
        np.testing.assert_allclose(flow[0], 0.0, atol=1e-12)

    def test_rigid_flow_preserves_pairwise_distances(self):
        points = np.array([[8.0, 3.0], [2.0, -4.0], [-1.0, 5.0]])
        flow = rigid_flow(points, np.array([[3.0, 1.0]]), np.array([1.2]))[0]
        before = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
        after_points = points + flow
        after = np.linalg.norm(after_points[:, None] - after_points[None, :], axis=-1)
        np.testing.assert_allclose(after, before, atol=1e-12)


class ScoreFlowTests(unittest.TestCase):
    def test_scores_match_direct_error_and_unknown_candidates_stay_unknown(self):
        rng = np.random.default_rng(26)
        targets = rng.normal(size=(7, 9, 2))
        responses = rng.normal(size=(5, 9, 2))
        length_scale = 4.5
        expected = np.mean(
            np.sum((targets[:, None] - responses[None, :]) ** 2, axis=-1), axis=-1
        ) / length_scale**2
        np.testing.assert_allclose(
            score_flows(targets, responses, length_scale), expected, atol=1e-12
        )
        valid = np.array([True, False, True, True, False])
        # Unknown physical responses must not contaminate valid columns.
        responses[~valid] = np.nan
        actual = score_flows(targets, responses, length_scale, valid_mask=valid)
        np.testing.assert_allclose(actual[:, valid], expected[:, valid], atol=1e-12)
        self.assertTrue(np.isnan(actual[:, ~valid]).all())

    def test_exact_response_has_zero_error(self):
        flow = np.arange(24, dtype=np.float64).reshape(3, 4, 2) / 7
        errors = score_flows(flow, flow, 10.0)
        np.testing.assert_allclose(np.diag(errors), 0.0, atol=1e-12)
        self.assertTrue(np.all(errors >= -1e-12))


class CleanGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="synthetic_clean_query_test_")
        cls.root = Path(cls.temporary.name)
        cls.bank = cls.root / "synthetic_bank"
        cls.fixture = synthetic_bank(cls.bank)
        cls.output = cls.root / "first"
        cls.report = generate_clean_queries(cls.bank, cls.output, seed=20261203)
        with np.load(cls.output / "references_clean.npz", allow_pickle=False) as data:
            cls.data = {name: data[name].copy() for name in data.files}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_counts_schema_and_unique_zero(self):
        data = self.data
        self.assertIsInstance(self.report, dict)
        expected_shapes = {
            "flow_clean": (1600, 128, 2),
            "translation": (1600, 2),
            "rotation": (1600,),
            "target_pose": (1600, 3),
        }
        for name, shape in expected_shapes.items():
            self.assertEqual(data[name].shape, shape, name)
            self.assertTrue(np.isfinite(data[name]).all(), name)
        for name in ("source", "motion_type", "split", "group_id", "anchor_index"):
            self.assertEqual(data[name].shape, (1600,), name)
        splits, counts = np.unique(data["split"], return_counts=True)
        self.assertEqual(dict(zip(splits.tolist(), counts.tolist())),
                         {"train": 1000, "validation": 200, "test": 400})
        zero = np.all(data["flow_clean"] == 0, axis=(1, 2))
        self.assertEqual(int(zero.sum()), 1)
        self.assertEqual(data["split"][zero].tolist(), ["train"])
        sources, counts = np.unique(data["source"], return_counts=True)
        self.assertEqual(dict(zip(sources.tolist(), counts.tolist())), {
            "response_neighborhood": 780,
            "random_se2": 580,
            "near_zero": 80,
            "out_of_range": 160,
        })

    def test_all_flows_match_saved_target_poses(self):
        points, _, _, local, _, _ = self.fixture
        reconstructed = np.array(
            [local @ rotation(pose[2]).T + pose[:2]
             for pose in self.data["target_pose"]]
        )
        np.testing.assert_allclose(
            reconstructed - points, self.data["flow_clean"], rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(
            self.data["flow_clean"].mean(axis=1), self.data["translation"],
            rtol=1e-6, atol=1e-6,
        )

    def test_groups_never_cross_splits_and_queries_exclude_calibration_anchors(self):
        data = self.data
        for group in np.unique(data["group_id"]):
            self.assertEqual(len(np.unique(data["split"][data["group_id"] == group])), 1)
        # A response-neighborhood query may name an anchor; it must not copy it.
        physical_responses = self.fixture[4]
        nearest = np.full(len(data["flow_clean"]), np.inf)
        for response in physical_responses:
            distance = np.mean((data["flow_clean"] - response) ** 2, axis=(1, 2))
            nearest = np.minimum(nearest, distance)
        self.assertTrue(np.all(nearest > 1e-12))

    def test_cross_split_queries_have_a_nonzero_flow_separation(self):
        # For a shared centered point cloud this is the exact RMS flow distance,
        # so the check does not depend on the generator's bucket/hash encoding.
        points, _, center, _, responses, _ = self.fixture
        radius_squared = np.mean(np.sum((points - center) ** 2, axis=1))
        a95 = np.percentile(np.sqrt(np.mean(np.sum(responses**2, axis=2), axis=1)), 95)
        for left, right in (("train", "validation"), ("train", "test"),
                            ("validation", "test")):
            left_mask = self.data["split"] == left
            right_mask = self.data["split"] == right
            d = (self.data["translation"][left_mask, None, :]
                 - self.data["translation"][None, right_mask, :])
            angle = (self.data["rotation"][left_mask, None]
                     - self.data["rotation"][None, right_mask])
            distance_squared = (np.sum(d**2, axis=2)
                                + 4 * radius_squared * np.sin(angle / 2)**2)
            self.assertGreaterEqual(float(np.sqrt(distance_squared.min())),
                                    (0.003 - 1e-6) * a95, (left, right))

    def test_generation_is_deterministic(self):
        output = self.root / "same_seed"
        generate_clean_queries(self.bank, output, seed=20261203)
        with np.load(output / "references_clean.npz", allow_pickle=False) as repeated:
            self.assertEqual(set(repeated.files), set(self.data))
            for name in self.data:
                np.testing.assert_array_equal(repeated[name], self.data[name], err_msg=name)

    def test_inconsistent_recorded_end_translation_is_rejected(self):
        bank_dir = self.root / "inconsistent_end_pose_bank"
        synthetic_bank(bank_dir)
        path = bank_dir / "response_bank.npz"
        with np.load(path, allow_pickle=False) as stored:
            bank = {name: stored[name].copy() for name in stored.files}
        # Preserve the rigid flow and rotation, corrupt only the saved body origin.
        bank["end_poses"][0, 0] += 10.0
        np.savez_compressed(path, **bank)
        with self.assertRaises(ValueError):
            generate_clean_queries(bank_dir, self.root / "invalid_end_output")

    def test_nonfinite_initial_pose_is_rejected(self):
        bank_dir = self.root / "nonfinite_pose_bank"
        synthetic_bank(bank_dir)
        path = bank_dir / "geometry.npz"
        with np.load(path, allow_pickle=False) as stored:
            geometry = {name: stored[name].copy() for name in stored.files}
        geometry["initial_pose"][0] = np.nan
        np.savez_compressed(path, **geometry)
        with self.assertRaises(ValueError):
            generate_clean_queries(bank_dir, self.root / "nonfinite_pose_output")


if __name__ == "__main__":
    unittest.main()
