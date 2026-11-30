import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL = {"label": "REAL"}


def fake(original):
    return {"label": "FAKE", "original": original}


class AuditCommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "dataset"
        self.root.mkdir()
        self.manifest = Path(temp.name) / "split assignments.csv"

    def metadata(self, part, records):
        folder = self.root / part
        folder.mkdir()
        (folder / "metadata.json").write_text(json.dumps(records), encoding="utf-8")

    def combined_metadata(self, rows):
        metadata_file = self.root / "combined metadata.csv"
        with metadata_file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["folder", "filename", "label", "original"])
            writer.writerows(rows)
        return metadata_file

    def audit(self, rows=None, metadata_input=None):
        if rows is not None:
            with self.manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["video", "split"])
                writer.writerows(rows)
        return subprocess.run(
            [sys.executable, "-m", "dfdc_split_audit",
             str(metadata_input or self.root), str(self.manifest)],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_independent_families_in_separate_splits(self):
        self.metadata("part", {"a.mp4": REAL, "b.mp4": REAL, "f.mp4": fake("a.mp4")})
        result = self.audit([
            ("part/a.mp4", "train"),
            ("part/f.mp4", "train"),
            ("part/b.mp4", "test"),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_two_fakes_leak_even_when_source_is_absent_from_manifest(self):
        self.metadata("part", {
            "base.mp4": REAL,
            "x.mp4": fake("base.mp4"),
            "y.mp4": fake("base.mp4"),
        })
        result = self.audit([("part/x.mp4", "train"), ("part/y.mp4", "validation")])
        self.assertEqual(result.returncode, 1, result.stderr)
        for expected in ("base.mp4", "train", "validation"):
            self.assertIn(expected, result.stdout)

    def test_local_source_wins_over_unrelated_copy_of_same_basename(self):
        self.metadata("one", {"base.mp4": REAL, "fake.mp4": fake("base.mp4")})
        self.metadata("two", {"base.mp4": REAL})
        result = self.audit([
            ("one/base.mp4", "train"),
            ("one/fake.mp4", "train"),
            ("two/base.mp4", "test"),
        ])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unique_cross_part_source_links_real_and_fake(self):
        self.metadata("one", {"base.mp4": REAL})
        self.metadata("two", {"fake.mp4": fake("base.mp4")})
        result = self.audit([("one/base.mp4", "train"), ("two/fake.mp4", "test")])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("base.mp4", result.stdout)

    def test_ambiguous_source_in_two_other_parts_is_incomplete(self):
        self.metadata("one", {"base.mp4": REAL})
        self.metadata("two", {"base.mp4": REAL})
        self.metadata("three", {"fake.mp4": fake("base.mp4")})
        result = self.audit([("three/fake.mp4", "test")])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("base.mp4", result.stderr)

    def test_unknown_manifest_video_is_invalid(self):
        self.metadata("one", {"base.mp4": REAL})
        result = self.audit([("one/missing.mp4", "test")])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("missing.mp4", result.stderr)

    def test_same_video_assigned_to_two_splits_leaks(self):
        self.metadata("one", {"base.mp4": REAL})
        result = self.audit([("one/base.mp4", "train"), ("one/base.mp4", "val")])
        self.assertEqual(result.returncode, 1, result.stderr)
        for expected in ("base.mp4", "train", "val"):
            self.assertIn(expected, result.stdout)

    def test_combined_csv_detects_source_family_across_parts(self):
        metadata_file = self.combined_metadata([
            ("part_0", "base.mp4", "REAL", ""),
            ("part_1", "fake.mp4", "FAKE", "base.mp4"),
        ])
        result = self.audit(
            [("part_0/base.mp4", "train"), ("part_1/fake.mp4", "test")],
            metadata_file,
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        for expected in ("base.mp4", "train", "test"):
            self.assertIn(expected, result.stdout)

    def test_combined_csv_missing_source_is_incomplete(self):
        metadata_file = self.combined_metadata([
            ("part_0", "fake.mp4", "FAKE", "absent.mp4"),
        ])
        result = self.audit([("part_0/fake.mp4", "train")], metadata_file)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("absent.mp4", result.stderr)

    def test_missing_manifest_is_invalid(self):
        self.metadata("one", {"base.mp4": REAL})
        result = self.audit()
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(self.manifest.name, result.stderr)

    def test_ambiguous_csv_columns_are_invalid(self):
        self.metadata("one", {"a.mp4": REAL, "b.mp4": REAL})
        cases = {
            "duplicate header": (
                "video,split,split\none/a.mp4,val,train\none/b.mp4,val,val\n"
            ),
            "extra value": "video,split\none/a.mp4,train,val\none/b.mp4,val\n",
            "missing value": "video,split,note\none/a.mp4,train\none/b.mp4,val,ok\n",
        }
        for name, contents in cases.items():
            with self.subTest(name=name):
                self.manifest.write_text(contents, encoding="utf-8")
                result = self.audit()
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertTrue(result.stderr.strip())

    def test_duplicate_json_keys_are_invalid(self):
        entries = {
            "filename": '"a.mp4":{"label":"REAL"},"a.mp4":{"label":"REAL"}',
            "label": '"a.mp4":{"label":"FAKE","label":"REAL"}',
        }
        for name, repeated_entry in entries.items():
            with self.subTest(name=name):
                (self.root / "metadata.json").write_text(
                    "{" + repeated_entry + ',"b.mp4":{"label":"REAL"}}',
                    encoding="utf-8",
                )
                result = self.audit([("a.mp4", "train"), ("b.mp4", "test")])
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertTrue(result.stderr.strip())


if __name__ == "__main__":
    unittest.main()
