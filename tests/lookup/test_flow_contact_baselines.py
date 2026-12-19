"""验证共用候选、可见 flow 与停止规则下的接触基线。"""

from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archive.lookup.flow_contact_baselines import (  # noqa: E402
    apply_stop,
    candidate_reference_flow,
    geometry_contacts,
    lookup_contacts,
    random_contacts,
    shared_stop_mask,
)
from archive.lookup.flow_contact_evaluate import evaluate_bank, grouped_mean_ci, summarize  # noqa: E402


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)],
                     [np.sin(angle), np.cos(angle)]], dtype=np.float64)


class CandidateReferenceFlowTests(unittest.TestCase):
    def test_candidate_flow_matches_independent_body_target_transform(self):
        # 候选不在输入材料点集合中，物体原点与材料点中心也不同。
        local_points = np.array([[-4.0, 2.0], [7.0, 1.0],
                                 [3.0, 10.0], [-2.0, 6.0]])
        local_candidates = np.array([[-8.0, 1.0], [9.0, 6.0], [0.0, 14.0]])
        body_position = np.array([21.0, -17.0])
        initial_angle = 0.71
        initial_points = local_points @ rotation(initial_angle).T + body_position
        candidates = local_candidates @ rotation(initial_angle).T + body_position
        translations = np.array([[0.0, 0.0], [1.5, -3.0], [-2.0, 4.0]])
        angles = np.array([0.0, 0.2, -0.9])
        actual = candidate_reference_flow(initial_points, candidates,
                                          translations, angles)
        expected = []
        for displacement, delta_angle in zip(translations, angles):
            target_angle = initial_angle + delta_angle
            target_center = initial_points.mean(axis=0) + displacement
            # 独立用物体局部几何中心与目标绝对姿态求候选点终态。
            target_origin = target_center - rotation(target_angle) @ local_points.mean(axis=0)
            target_candidates = local_candidates @ rotation(target_angle).T + target_origin
            expected.append(target_candidates - candidates)
        self.assertEqual(actual.shape, (3, 3, 2))
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_translation_has_the_same_flow_at_all_candidates(self):
        material = np.array([[3.0, -1.0], [7.0, 2.0], [4.0, 8.0]])
        candidates = np.array([[3.0, -1.0], [40.0, -10.0], [-7.0, 32.0]])
        displacement = np.array([[2.5, -7.0], [-1.0, 0.2]])
        flow = candidate_reference_flow(material, candidates, displacement,
                                        np.zeros(len(displacement)))
        np.testing.assert_allclose(flow, np.broadcast_to(displacement[:, None], flow.shape),
                                   atol=1e-12)


class GeometryContactTests(unittest.TestCase):
    def test_magnitude_matters_invalid_candidates_are_ignored_and_ties_are_stable(self):
        normals = np.array([[-1.0, 0.0], [-1.0, 0.0],
                            [np.nan, np.nan], [0.0, -1.0]])
        valid = np.array([True, True, False, True])
        flow = np.array([
            [[0.1, 0.0], [5.0, 5.0], [np.nan, np.nan], [0.0, 4.0]],
            [[2.0, 0.0], [2.0, 9.0], [np.nan, np.nan], [0.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan], [0.0, 0.0]],
        ])
        # 第一行夹角最好的接触为0，但内法向位移最大的接触为1。
        # 第二、三行的同分情况选择最先出现的合法候选。
        np.testing.assert_array_equal(geometry_contacts(flow, normals, valid), [1, 0, 0])

    def test_geometry_selection_rotates_with_flow_and_normals(self):
        normal = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]])
        flow = np.array([[[2.0, 0.0], [0.0, 4.0], [-1.0, 0.0]],
                         [[5.0, 1.0], [0.0, 2.0], [-3.0, 0.0]]])
        valid = np.ones(3, dtype=bool)
        before = geometry_contacts(flow, normal, valid)
        transform = rotation(1.23)
        after = geometry_contacts(flow @ transform.T, normal @ transform.T, valid)
        np.testing.assert_array_equal(before, after)

    def test_no_legal_candidate_is_an_explicit_error(self):
        with self.assertRaises(ValueError):
            geometry_contacts(np.zeros((2, 3, 2)), np.ones((3, 2)),
                              np.zeros(3, dtype=bool))


class RandomContactTests(unittest.TestCase):
    def test_random_is_reproducible_uses_only_legal_candidates_and_covers_them(self):
        valid = np.array([False, True, False, True, True, False])
        first = random_contacts(valid, 10000, seed=20261203)
        again = random_contacts(valid, 10000, seed=20261203)
        different = random_contacts(valid, 10000, seed=20261204)
        self.assertEqual(first.shape, (10000,))
        np.testing.assert_array_equal(first, again)
        self.assertFalse(np.array_equal(first, different))
        np.testing.assert_array_equal(np.unique(first), [1, 3, 4])
        self.assertTrue(np.all(valid[first]))
        # 大样本检查能发现按原始边界索引或非均匀权重抽样的错误。
        fractions = np.array([(first == i).mean() for i in (1, 3, 4)])
        self.assertTrue(np.all(np.abs(fractions - 1 / 3) < 0.025), fractions)

    def test_one_legal_candidate_and_empty_query_batch(self):
        valid = np.array([False, False, True, False])
        np.testing.assert_array_equal(random_contacts(valid, 7, seed=3), np.repeat(2, 7))
        self.assertEqual(random_contacts(valid, 0, seed=3).shape, (0,))

    def test_no_legal_candidate_is_an_explicit_error(self):
        with self.assertRaises(ValueError):
            random_contacts(np.zeros(4, dtype=bool), 5, seed=3)


class LookupContactTests(unittest.TestCase):
    def test_lookup_matches_direct_visible_input_error_with_invalid_nan_and_ties(self):
        responses = np.array([
            [[np.nan, np.nan], [np.nan, np.nan]],
            [[1.0, 0.0], [1.0, 0.0]],
            [[1.0, 0.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ])
        inputs = np.array([[[1.0, 0.0], [1.0, 0.0]],
                           [[0.0, 0.0], [0.0, 0.0]],
                           [[0.8, 0.2], [0.6, -0.1]]])
        valid = np.array([False, True, True, True])
        legal = np.flatnonzero(valid)
        direct = np.mean(np.sum(
            (inputs[:, None] - responses[None, valid])**2, axis=-1), axis=-1) / 7.0**2
        expected = legal[np.argmin(direct, axis=1)]
        np.testing.assert_array_equal(lookup_contacts(inputs, responses, 7.0, valid),
                                      expected)
        self.assertEqual(expected[0], 1)  # 同分时选最小合法索引。
        self.assertEqual(expected[1], 3)


class SharedStopTests(unittest.TestCase):
    def test_stop_uses_point_vector_rms_and_inclusive_threshold(self):
        inputs = np.zeros((6, 4, 2))
        inputs[1, :, :] = [0.3, 0.4]  # 向量长度恰为0.5。
        inputs[2, :, :] = [0.51, 0.0]
        inputs[3, 0, :] = [1.0, 0.0]  # 4点RMS为0.5，不能按最大点判断。
        inputs[4, 0, :] = [1.01, 0.0]
        inputs[5, :, :] = [0.4, 0.4]  # 单坐标小于阈值，但向量RMS超过阈值。
        np.testing.assert_array_equal(shared_stop_mask(inputs),
                                      [True, True, False, True, False, False])
        np.testing.assert_array_equal(shared_stop_mask(inputs, threshold_px=0.1),
                                      [True, False, False, False, False, False])

    def test_stop_application_preserves_input_and_only_replaces_stopped_indices(self):
        indices = np.array([4, 2, 7], dtype=np.int64)
        stops = np.array([False, True, False])
        actual = apply_stop(indices, stops)
        np.testing.assert_array_equal(actual, [4, -1, 7])
        np.testing.assert_array_equal(indices, [4, 2, 7])
        self.assertFalse(np.shares_memory(actual, indices))

    def test_unimprovable_nonzero_query_does_not_trigger_an_oracle_stop(self):
        inputs = np.broadcast_to([2.0, 0.0], (1, 4, 2)).copy()
        responses = np.array([np.broadcast_to([-1.0, 0.0], (4, 2)),
                              np.broadcast_to([-2.0, 0.0], (4, 2))])
        direct_errors = np.mean(np.sum((inputs[:, None] - responses)**2, axis=-1), axis=-1)
        hold_error = np.mean(np.sum(inputs**2, axis=-1), axis=-1)
        self.assertTrue(np.all(direct_errors > hold_error[:, None]))
        # 候选均不如hold只是离线诊断；普通非零请求依然执行所选接触。
        stops = shared_stop_mask(inputs)
        np.testing.assert_array_equal(stops, [False])
        chosen = lookup_contacts(inputs, responses, 10.0, np.ones(2, dtype=bool))
        np.testing.assert_array_equal(apply_stop(chosen, stops), [0])


class EvaluationSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        points = np.array([[-1.0, -1.0], [1.0, -1.0],
                           [1.0, 1.0], [-1.0, 1.0]]) + [7.0, 9.0]
        responses = np.array([np.broadcast_to([5.0, 0.0], (4, 2)),
                              np.broadcast_to([-5.0, 0.0], (4, 2))])
        cls.dataset = {
            "geometry": {"initial_points": points,
                         "candidate_points": points[[0, 1]],
                         "candidate_normals": np.array([[-1.0, 0.0], [0.0, -1.0]]),
                         "length_scale": np.sqrt(8.0)},
            "bank": {"flow_exec": responses,
                     "contact_success": np.ones(2, dtype=bool)},
            "valid": np.ones(2, dtype=bool),
            "hold": np.zeros_like(responses),
        }
        translations = np.array([[0.2, 0.0], [5.0, 0.0], [0.0, 2.0]])
        inputs = np.broadcast_to(translations[:, None], (3, 4, 2)).copy()
        cls.queries = {"flow_input": inputs, "flow_target": inputs.copy(),
                       "translation": translations, "rotation": np.zeros(3),
                       "group_id": np.array(["small", "reachable", "unreachable"])}
        cls.result = evaluate_bank(cls.dataset, cls.queries, random_seed_count=7)

    def test_common_stop_and_oracle_keep_unimprovable_nonzero_query_active(self):
        result = self.result
        np.testing.assert_array_equal(result["stop"], [True, False, False])
        for indices in result["selections"].values():
            self.assertTrue(np.all(indices[:, 0] == -1))
            self.assertTrue(np.all(indices[:, 1:] >= 0))
        # 第0条使用共同停止后的hold；第2条所有推动都比hold差，但不oracle停止。
        self.assertAlmostEqual(result["oracle_errors"][0], 0.04 / 8.0)
        self.assertGreater(result["oracle_errors"][2], result["hold_errors"][2])
        np.testing.assert_allclose(result["selected_errors"]["lookup"][0],
                                   result["oracle_errors"], atol=1e-12)
        np.testing.assert_allclose(result["metrics"]["lookup"]["mean_normalized_regret"],
                                   0.0, atol=1e-12)

    def test_summary_averages_random_seeds_before_counting_queries(self):
        summary = summarize(self.result, self.queries, np.ones(3, dtype=bool),
                            bootstrap_samples=200)
        self.assertEqual(summary["query_count"], 3)
        self.assertEqual(summary["clean_group_count"], 3)
        self.assertEqual(summary["stop_count"], 1)
        self.assertEqual(summary["no_candidate_improves_active_count"], 1)
        raw = self.result["metrics"]["random"]["mean_rms_px"]
        self.assertEqual(raw.shape, (7, 3))
        self.assertAlmostEqual(summary["methods"]["random"]["mean_rms_px"]["mean"],
                               raw.mean(axis=0).mean())
        self.assertAlmostEqual(summary["methods"]["random"]["mean_rms_px"]["seed_mean_std"],
                               raw.mean(axis=1).std(ddof=1))

    def test_bootstrap_resamples_whole_groups_and_keeps_query_weighted_mean(self):
        # 三条重复请求为同一组。按行bootstrap会低估该组的不确定性。
        values = np.array([0.0, 0.0, 0.0, 10.0])
        groups = np.array(["a", "a", "a", "b"])
        mean, interval = grouped_mean_ci(values, groups, resamples=2000, seed=27)
        np.testing.assert_allclose(mean, [2.5], atol=1e-12)
        np.testing.assert_allclose(interval[:, 0], [0.0, 10.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
