import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon

from pushany import analytic_contact as ac


def sample_asset(count=3, *, circle=False):
    if circle:
        angles = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        ring = 10 * np.column_stack((np.cos(angles), np.sin(angles)))
        fractions = np.arange(count) * 2 * np.pi / count
        normals = np.column_stack((np.cos(fractions), np.sin(fractions)))
        points = normals * 10
    else:
        ring = np.array([[-10, -5], [10, -5], [10, 5], [-10, 5]], dtype=float)
        points = np.column_stack((np.full(count, 10.0), np.linspace(-4.0, 4.0, count)))
        normals = np.tile([1.0, 0.0], (count, 1))
    polygon = Polygon(ring)
    return SimpleNamespace(
        points_local=points, normals_local=normals, candidate_mask=np.ones(count, dtype=bool),
        mass=1.0, moment=50.0, convex_parts=(ring,), config=SimpleNamespace(length_scale=20.0),
        polygon=polygon, reference_polygon=polygon, geometry_hash=f"g{count}", mesh_hash=f"m{count}",
        sampling_hash=f"s{count}"
    )


class PointForceTests(unittest.TestCase):
    config = ac.PointForceConfig(force=20.0, dt=0.01, steps=12)

    def test_radial_force_on_circle_and_exact_hold(self):
        asset = sample_asset(circle=True)
        bank = ac.collect_point_bank(asset, self.config, initial_pose=(2, 4, 0.7))
        self.assertTrue(bank.label_mask.all())
        np.testing.assert_array_equal(bank.poses[:, 0], np.broadcast_to(bank.initial_pose, (3, 3)))
        np.testing.assert_allclose(bank.poses[:, :, 2], 0.7, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(bank.hold_poses, np.broadcast_to(bank.initial_pose, (13, 3)))
        np.testing.assert_allclose(np.linalg.norm(bank.force_world, axis=-1), 20.0, atol=1e-10)
        self.assertLess(bank.poses[0, -1, 0], bank.initial_pose[0])

    def test_rotating_force_and_point_use_current_pose(self):
        asset = sample_asset()
        bank = ac.collect_point_bank(asset, self.config, initial_pose=(2, 4, 0.7))
        self.assertLess(bank.poses[0, -1, 2], 0.7)
        self.assertGreater(bank.poses[-1, -1, 2], 0.7)
        for i in (0, 2):
            angle = bank.poses[i, :, 2]
            cos, sin = np.cos(angle), np.sin(angle)
            rot = np.stack((cos, -sin, sin, cos), axis=1).reshape(-1, 2, 2)
            np.testing.assert_allclose(
                bank.point_world[i], bank.poses[i, :, :2] + rot @ asset.points_local[i], atol=1e-12
            )
            np.testing.assert_allclose(
                bank.force_world[i], -self.config.force * (rot[:-1] @ asset.normals_local[i]), atol=1e-12
            )
        reversed_order = ac.collect_point_bank(asset, self.config, initial_pose=(2, 4, 0.7), candidate_ids=[2, 1, 0])
        np.testing.assert_array_equal(bank.poses, reversed_order.poses)

    def test_closed_hole_points_are_valid_ideal_contacts(self):
        outer = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], dtype=float)
        hole = np.array([[-4, -4], [-4, 4], [4, 4], [4, -4]], dtype=float)
        import shapely

        asset = sample_asset(count=1)
        asset.polygon = asset.reference_polygon = Polygon(outer, [hole])
        asset.convex_parts = tuple(np.asarray(t.exterior.coords)[:-1]
                                   for t in shapely.constrained_delaunay_triangles(asset.polygon).geoms)
        asset.points_local = np.array([[4.0, 0.0]])
        asset.normals_local = np.array([[-1.0, 0.0]])
        bank = ac.collect_point_bank(asset, self.config)
        self.assertTrue(bank.label_mask[0])
        self.assertGreater(bank.poses[0, -1, 0], 0)
        target = bank.poses[:, -1]
        labels = ac.score_point_bank(bank, target)
        self.assertTrue(labels["label_mask"][0, 0])
        self.assertAlmostEqual(labels["max_coverage"][0, 0], 1, places=10)
        self.assertEqual(labels["peak_step"][0, 0], self.config.steps)

    def test_unknown_failure_and_unobserved_preserve_masks(self):
        asset = sample_asset()
        original = ac._run_point

        def fail_one(asset, config, pose, point, normal):
            if config.force and point[1] < 0:
                raise FloatingPointError("injected simulation failure")
            return original(asset, config, pose, point, normal)

        with patch.object(ac, "_run_point", side_effect=fail_one):
            bank = ac.collect_point_bank(asset, self.config, candidate_ids=[0, 2])
        np.testing.assert_array_equal(bank.label_mask, [False, False, True])
        np.testing.assert_array_equal(bank.observed_mask, [True, False, True])
        np.testing.assert_array_equal(bank.status, ["simulation_failed", "unobserved", "ok"])
        np.testing.assert_array_equal(asset.candidate_mask, [True, True, True])
        labels = ac.score_point_bank(bank, bank.poses[2, -1:])
        np.testing.assert_array_equal(labels["label_mask"], [[False, False, True]])
        np.testing.assert_array_equal(labels["peak_step"], [[-1, -1, self.config.steps]])
        self.assertTrue(np.isnan(labels["contact_score"][0, :2]).all())
        self.assertAlmostEqual(labels["contact_score"][0, 2], 1.0, places=10)

    def test_score_includes_initial_pose_and_supports_reference_selection(self):
        bank = ac.collect_point_bank(sample_asset(), self.config)
        explicit = [[0.0, 0.0, 0.0]]
        for coverage_geometry in ("mesh", "reference"):
            labels = ac.score_point_bank(bank, explicit, coverage_geometry=coverage_geometry)
            np.testing.assert_array_equal(labels["peak_step"], [[0, 0, 0]])
            np.testing.assert_allclose(labels["contact_score"], 1.0, atol=1e-12)


class PointDatasetTests(unittest.TestCase):
    def _make(self, path, count=3):
        return ac.build_pilot_dataset(
            sample_asset(count), path, config=ac.PointForceConfig(force=36, steps=12),
            queries=[[0.16, 0.005, 0.005], [0.0, 0.0, 0.0]],
            candidate_ids=[0, 1] if count == 3 else None,
        )

    def test_round_trip_mixed_sizes_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            data1, data2 = Path(temp) / "first", Path(temp) / "second"
            one = self._make(data1)
            two = self._make(data2, 5)
            self.assertEqual(one["query_source"], "explicit")
            self.assertEqual(one["label_count"], 4)
            self.assertEqual(two["label_count"], 10)
            self.assertEqual(one["score_transform"], "identity")
            self.assertEqual(one, json.loads((data1 / "manifest.json").read_text()))
            samples = ac.AnalyticContactDataset([data1, data2])
            self.assertEqual(len(samples), 4)
            batch = ac.collate_contact_samples([samples[0], samples[2]])
            self.assertEqual(batch["flow_ref"].shape, (2, 5, 2))
            np.testing.assert_array_equal(batch["candidate_mask"][0], [1, 1, 1, 0, 0])
            np.testing.assert_array_equal(batch["label_mask"][0], [1, 1, 0, 0, 0])
            np.testing.assert_array_equal(batch["candidate_id"][0], [0, 1, 2, -1, -1])
            self.assertTrue(np.isnan(batch["contact_score"][0, 2:]).all())
            self.assertEqual(samples[0]["query_motion_local"][0], 0.16)
            with (data1 / "dataset.npz").open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "integrity"):
                ac.AnalyticContactDataset(data1)

    def test_padding_invariant_training_and_selection(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is an optional training dependency")
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as temp:
            data1, data2 = Path(temp) / "first", Path(temp) / "second"
            self._make(data1)
            self._make(data2, 5)
            samples = ac.AnalyticContactDataset([data1, data2])
            minibatch = [samples[0], samples[2]]
            batch = {k: torch.from_numpy(v) for k, v in ac.collate_contact_samples(minibatch).items()}
            larger = {k: torch.from_numpy(v) for k, v in ac.collate_contact_samples(minibatch, max_candidates=12).items()}
            larger["points_local"][~larger["candidate_mask"]] = torch.nan
            model = ac.make_contact_model(16)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

            def predict(sample):
                return model(*(sample[k] for k in ("points_local", "normals_local", "flow_ref", "candidate_mask")))

            before = predict(batch)
            torch.testing.assert_close(predict(larger)[:, :5], before)
            loss = ac.masked_contact_loss(before, batch["contact_score"], batch["candidate_mask"], batch["label_mask"])
            self.assertTrue(loss.isfinite())
            loss.backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
            optimizer.step()
            self.assertTrue(torch.any(predict(batch) != before))
            pred = torch.tensor([[0.1, 0.2, 0.3, 10.0], [1.0, 1.0, 1.0, 1.0]])
            candidates = torch.tensor([[True, True, True, False], [False, False, False, False]])
            eligible = torch.tensor([[True, True, False, True], [False, False, False, False]])
            torch.testing.assert_close(ac.select_contact(pred, candidates), torch.tensor([2, -1]))
            torch.testing.assert_close(ac.select_contact(pred, candidates, eligible), torch.tensor([1, -1]))


if __name__ == "__main__":
    unittest.main()
