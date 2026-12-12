"""Font topology, group splits, portable datasets, Gym contract and evaluation."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
from shapely import affinity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pushany
from pushany.dataset import ContactDataset, validate_release
from pushany.evaluate import baseline, evaluate
from pushany.verify import audit_release
from pushany.env import ContactTaskEnv
from pushany_alphabet import default_font, geometry_similarity, glyph_polygon, make_release
from flow_contact_pushany_geometry import build_shape_asset, save_shape_asset
from pushany_bank import collect_bank
from pushany_labels import QueryConfig, build_dataset
from Project.probes.pushany_mixed_data import plan as plan_supplemental


class GlyphTests(unittest.TestCase):
    def test_native_holes_and_disconnected_dot(self):
        for character, holes in (("O", 1), ("B", 2)):
            with self.subTest(character=character):
                poly, meta = glyph_polygon(default_font(), character)
                self.assertTrue(poly.is_valid)
                self.assertEqual(poly.geom_type, "Polygon")
                self.assertEqual(len(poly.interiors), holes)
                self.assertEqual(meta["components"], 1)
        poly, _ = glyph_polygon(default_font(), "i")
        self.assertEqual(poly.geom_type, "MultiPolygon")
        self.assertEqual(len(poly.geoms), 2)

    def test_group_match_accepts_rotation_and_reflection_but_not_changed_material(self):
        asset = build_shape_asset([[-60,-60],[60,-60],[60,-20],[-20,-20],[-20,60],[-60,60]])
        poly = asset.polygon
        transformed = affinity.rotate(affinity.scale(poly, xfact=-1, origin=(0,0)), .61, origin=(0,0), use_radians=True)
        self.assertIsNotNone(geometry_similarity(poly, transformed, asset.config.length_scale))
        rectangle = build_shape_asset([[-60,-40],[60,-40],[60,40],[-60,40]])
        self.assertIsNone(geometry_similarity(poly, rectangle.polygon, asset.config.length_scale))


class SDKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        records = {}
        for key, split, vertices in (
                ("upper-I", "train", [[-60,-40],[60,-40],[60,40],[-60,40]]),
                ("upper-L", "test", [[-60,-60],[60,-60],[60,-20],[-20,-20],[-20,60],[-60,60]])):
            asset = build_shape_asset(vertices)
            directory = save_shape_asset(asset, cls.root / "assets" / key)
            collect_bank(directory, cls.root / "banks" / key, candidate_ids=[0,128,255], run_qc=False)
            build_dataset(cls.root / "banks" / key, cls.root / "datasets" / key,
                          split=split, shape_group_id=key,
                          query_config=QueryConfig(response_neighborhood=2,random_se2=4,difficult_combination=1,
                                                   near_zero=2,out_of_range=1,calibration_count=2))
            records[key] = dict(shape_id=key,character=key[-1],split=split,shape_group_id=key,
                                asset=f"assets/{key}",geometry_hash=asset.geometry_hash,sampling_hash=asset.sampling_hash)
        # A sparse fixture is sufficient for API tests; full release requires 256 observations.
        shapes = [dict(**record, dataset=f"datasets/{key}",query_count=10,labeled_candidates=3)
                  for key,record in records.items()]
        files = {str(p.relative_to(cls.root)): __import__('hashlib').sha256(p.read_bytes()).hexdigest()
                 for folder in ("assets","datasets") for p in (cls.root/folder).rglob('*') if p.is_file()}
        cls.release = dict(schema_version=1,dataset_version="test_fixture",shapes=shapes,files_sha256=files)
        (cls.root/'release.json').write_text(json.dumps(cls.release))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_dataset_inputs_are_finite_and_scores_stay_out_of_observation(self):
        dataset = ContactDataset(self.root, "train")
        self.assertEqual(len(dataset), 10)
        obs = dataset.observation(0)
        self.assertEqual(set(obs), {"points_local","normals_local","flow_ref"})
        for value in obs.values():
            self.assertEqual(value.shape,(256,2))
            self.assertEqual(value.dtype,np.float32)
            self.assertTrue(np.isfinite(value).all())
        sample = dataset[0]
        self.assertEqual(sample['label_mask'].sum(),3)
        self.assertTrue(np.isfinite(sample['contact_score']).all())
        self.assertEqual(dataset.geometry(0)['boundary_points_local'].shape,(512,2))

    def test_received_data_has_independent_geometric_audit(self):
        report = audit_release(self.root)
        self.assertEqual(report['shape_count'],2)
        self.assertEqual(report['valid_score_count'],60)
        self.assertLess(report['max_peak_area_error'],1e-10)

    def test_gym_checker_and_physics_reward_match_offline_teacher(self):
        env = ContactTaskEnv(self.root, "test", render_mode="rgb_array")
        try:
            check_env(env, skip_render_check=True)
            obs, _ = env.reset(seed=7, options={"query_index":0})
            expected = env.dataset._item(0)[2]['labels']['coverage_max'][0,0]
            _, reward, terminated, truncated, info = env.step(0)
            self.assertAlmostEqual(reward,expected,places=10)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertIn('coverage_end',info)
            self.assertEqual(env.render().shape,(680,680,3))
            with self.assertRaises(RuntimeError): env.step(0)
        finally:
            env.close()

    def test_registered_environment_and_seeded_queries(self):
        env = gym.make('PushAnyContact-v0', data_root=self.root,split='test')
        try:
            first, info = env.reset(seed=42)
            second, again = env.reset(seed=42)
            self.assertEqual(info,again)
            np.testing.assert_array_equal(first['flow_ref'],second['flow_ref'])
        finally:
            env.close()

    def test_relocated_data_does_not_need_source_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            relocated = Path(temp)/'data'
            relocated.mkdir()
            for folder in ('assets','datasets'):
                shutil.copytree(self.root/folder,relocated/folder)
            shutil.copyfile(self.root/'release.json',relocated/'release.json')
            dataset = ContactDataset(relocated,'test')
            self.assertEqual(dataset[0]['shape_id'],'upper-L')
            env = ContactTaskEnv(relocated,'test')
            try:
                env.reset(options={'query_index':0}); self.assertTrue(np.isfinite(env.step(0)[1]))
            finally: env.close()

    def test_offline_evaluation_oracle_and_unknown_selection(self):
        dataset = ContactDataset(self.root,'test')
        result = evaluate(dataset,None,oracle=True)
        self.assertEqual(result['shape_macro']['regret'],0)
        result = evaluate(dataset,lambda obs: np.eye(1,256,1)[0])
        self.assertEqual(result['shape_macro']['invalid_selection'],1)
        self.assertIsNone(result['shape_macro']['coverage_max'])
        with self.assertRaises(ValueError): evaluate(dataset,lambda obs: np.ones(12))
        with self.assertRaises(ValueError): evaluate(dataset,None,oracle=True,mode='physics')

    def test_cross_split_groups_and_tampered_data_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            relocated=Path(temp)/'data';shutil.copytree(self.root,relocated)
            release=json.loads((relocated/'release.json').read_text())
            release['shapes'][1]['shape_group_id']=release['shapes'][0]['shape_group_id']
            (relocated/'release.json').write_text(json.dumps(release))
            with self.assertRaisesRegex(ValueError,'leaks'):validate_release(relocated)
            (relocated/'release.json').write_text(json.dumps(self.release))
            with (relocated/'datasets/upper-I/training.npz').open('ab') as stream:stream.write(b'bad')
            with self.assertRaisesRegex(ValueError,'checksum'):validate_release(relocated)

    def test_supplemental_training_shape_rejects_frozen_test_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            alphabet, work = root/'alphabet', root/'work'
            alphabet.mkdir()
            record = self.release['shapes'][1]
            shutil.copytree(self.root/record['asset'], alphabet/record['asset'])
            (alphabet/'catalog.json').write_text(json.dumps(dict(version='fixture',
                shapes={'upper-L':dict(record, status='ready')})))
            shutil.copytree(self.root/record['asset'], work/'assets/ring')
            with self.assertRaisesRegex(ValueError, 'frozen validation/test'):
                plan_supplemental(alphabet, work)

    def test_supplemental_training_duplicates_reuse_existing_group(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            alphabet, work = root/'alphabet', root/'work'
            alphabet.mkdir()
            record = self.release['shapes'][0]
            shutil.copytree(self.root/record['asset'], alphabet/record['asset'])
            (alphabet/'catalog.json').write_text(json.dumps(dict(version='fixture',
                shapes={'upper-I':dict(record, status='ready')})))
            for name in ('ring','c-shape','star','arrow'):
                shutil.copytree(self.root/record['asset'], work/'assets'/name)
            records = plan_supplemental(alphabet, work)
            self.assertEqual({r['shape_group_id'] for r in records}, {record['shape_group_id']})
            self.assertEqual({r['split'] for r in records}, {'train'})


if __name__=='__main__':
    unittest.main()
