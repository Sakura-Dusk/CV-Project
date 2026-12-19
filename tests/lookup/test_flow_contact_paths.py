"""校验历史 provenance 在不存在旧采集路径的 checkout 中按内容解析。"""

import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from archive.lookup.flow_contact_paths import (resolve_base_bank_directory, resolve_provenance_path,
                                verify_provenance_inputs)


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ProvenancePathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "relocated-checkout"
        self.data = self.root / "data/flow_contact"
        self.base = self.data / "pilot_t_v1"
        self.multi = self.data / "pilot_t_multiscale_v1"
        self.base.mkdir(parents=True)
        self.multi.mkdir()
        self.missing = Path(self.temporary.name) / "deleted-original-checkout"

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return path

    def test_original_base_relative_sibling_and_missing_absolute_fallback(self):
        self.assertEqual(resolve_base_bank_directory(str(self.base), self.multi), self.base)
        self.assertEqual(resolve_base_bank_directory("../pilot_t_v1", self.multi), self.base)
        self.assertEqual(resolve_base_bank_directory(self.missing / "pilot_t_v1", self.multi), self.base)
        self.missing.mkdir()
        (self.missing / "pilot_t_v1").mkdir()
        self.assertEqual(resolve_base_bank_directory(self.missing / "pilot_t_v1", self.multi), self.base)
        with self.assertRaises(FileNotFoundError):
            resolve_base_bank_directory(self.missing / "unknown_bank", self.multi)

    def test_existing_wrong_source_uses_hash_matching_collection_snapshot(self):
        original = self.write("flow_contact_bank.py", "postprocessed source")
        snapshot = self.write("data/flow_contact/pilot_t_v1/source/flow_contact_bank_at_collection.py",
                              "original collection source")
        self.assertEqual(resolve_provenance_path(original, self.multi, digest(snapshot)), snapshot)
        self.assertEqual(resolve_provenance_path(original, self.multi, digest(original)), original)

    def test_missing_original_maps_data_suffix_and_vendor_source_by_hash(self):
        data = self.write("data/flow_contact/pilot_t_v1/context.json", "recorded physical context")
        vendor = self.write("data/flow_contact/source/gym_pusht_0.1.8.py", "recorded environment source")
        recorded_data = str(self.missing / "data/flow_contact/pilot_t_v1/context.json")
        recorded_environment = str(self.missing / ".venv/lib/python3.12/site-packages/gym_pusht/envs/pusht.py")
        manifest = {"source_input_sha256": {recorded_data: digest(data), recorded_environment: digest(vendor)}}
        self.assertFalse(Path(recorded_data).exists())
        self.assertEqual(verify_provenance_inputs(manifest, self.multi),
                         {recorded_data: data, recorded_environment: vendor})
        vendor.write_text("different environment version")
        with self.assertRaises(ValueError):
            verify_provenance_inputs(manifest, self.multi)

    def test_archived_environment_source_precedes_matching_installed_file(self):
        installed = self.write(".venv/lib/python3.12/site-packages/gym_pusht/envs/pusht.py", "recorded source")
        archived = self.write("data/flow_contact/source/gym_pusht_0.1.8.py", "recorded source")
        self.assertEqual(resolve_provenance_path(installed, self.multi, digest(archived)), archived)

    @unittest.skipUnless((ROOT / "data/flow_contact/source/gym_pusht_0.1.8.py").is_file(),
                         "需要已归档的采集环境源码")
    def test_real_manifest_copy_verifies_without_any_original_external_paths(self):
        original = ROOT / "data/flow_contact/pilot_t_multiscale_v1"
        manifest = json.loads((original / "manifest-multiscale.json").read_text())
        remapped = {}
        for recorded, expected in manifest["source_input_sha256"].items():
            path = Path(recorded)
            if path.name == "pusht.py":
                source = ROOT / "data/flow_contact/source/gym_pusht_0.1.8.py"
                destination = self.data / "source/gym_pusht_0.1.8.py"
                old_relative = Path(".venv/lib/python3.12/site-packages/gym_pusht/envs/pusht.py")
            elif path.name == "flow_contact_bank.py":
                source, destination = ROOT / "archive/lookup" / path.name, self.root / "archive/lookup" / path.name
                old_relative = Path(path.name)
            else:
                source = ROOT / "data/flow_contact/pilot_t_v1" / path.name
                destination = self.base / path.name
                old_relative = Path("data/flow_contact/pilot_t_v1") / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            self.assertEqual(digest(destination), expected)
            missing_original = self.missing / old_relative
            self.assertFalse(missing_original.exists())
            remapped[str(missing_original)] = expected
        copied_manifest = {**manifest, "source_input_sha256": remapped}
        for recorded_manifest in (manifest, copied_manifest):
            resolved = verify_provenance_inputs(recorded_manifest, self.multi)
            self.assertEqual(len(resolved), 6)
            self.assertTrue(all(path.is_relative_to(self.root) for path in resolved.values()))
        self.assertEqual(manifest["source_input_sha256"],
                         json.loads((original / "manifest-multiscale.json").read_text())["source_input_sha256"])


if __name__ == "__main__":
    unittest.main()
