import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from name_classification.dataset import PARTS, prepare, read_split, validate_split


class DatasetTests(unittest.TestCase):
    def test_prepare_is_reproducible_and_groups_normalized_spellings(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.tsv"
            rows = [(f"{label}{index:02}", label) for label in ("A", "B") for index in range(40)]
            rows += [("a00", "A"), ("Ａ00", "B")]
            with source.open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream, delimiter="\t").writerows(rows)
            first = prepare(source, root / "first", seed=42)
            second = prepare(source, root / "second", seed=42)
            self.assertEqual(first, second)
            self.assertEqual(first["original_rows"], 82)
            self.assertEqual(first["deduplicated_rows"], 81)
            partition = read_split(root / "first")
            together = [part for part in PARTS if ("a00", "A") in partition[part]]
            self.assertEqual(len(together), 1)
            self.assertIn(("a00", "B"), partition[together[0]])

    def test_validate_rejects_cross_split_spellings(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_split({"train": [("Doe", "A"), ("foo", "B")],
                            "validation": [("bar", "A"), ("doe", "B")],
                            "test": [("fizz", "A"), ("buzz", "B")]})


if __name__ == "__main__":
    unittest.main()
