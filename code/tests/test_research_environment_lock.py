import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.build_research_environment_lock import artifact_record, package_versions


class ResearchEnvironmentLockTest(unittest.TestCase):
    def test_artifact_record_hashes_exact_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.csv"
            payload = b"a,b\n1,2\n"
            path.write_bytes(payload)
            record = artifact_record(path)
        self.assertEqual(record["size_bytes"], len(payload))
        self.assertEqual(record["sha256"], hashlib.sha256(payload).hexdigest())

    def test_package_lock_has_declared_core_packages(self) -> None:
        versions = package_versions()
        self.assertIn("torch", versions)
        self.assertIn("transformers", versions)
        self.assertTrue(all(isinstance(value, str) and value for value in versions.values()))


if __name__ == "__main__":
    unittest.main()
