"""Validation diagnostics tests, with all output under temporary directories."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from nmt.diagnostics import bucket, diagnose, repeated_phrase



class DiagnosticsTest(unittest.TestCase):
    def test_boundaries_and_repetition(self):
        self.assertEqual([bucket(n) for n in (8, 9, 11, 12, 13, 14)],
                         ["≤8", "9–11", "9–11", "12–13", "12–13", "≥14"])
        for width in range(1, 5):
            phrase = " ".join("red dog at home".split()[:width])
            self.assertEqual(repeated_phrase(f"{phrase}, {phrase.upper()}, {phrase}."), phrase)
            self.assertEqual(repeated_phrase(f"{phrase} {phrase}"), "")
        self.assertEqual(repeated_phrase("and...and...a cat and"), "")
        self.assertEqual(repeated_phrase(".,.;.,.;.,.;"), "")
        self.assertEqual(repeated_phrase("long-haired-haired-haired"), "haired")

    def test_groups_and_original_line_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            rows = [
                dict(line=7, de="ein Hund", reference="a dog", hypothesis="", ended=True),
                dict(line=10, de="a " * 9, reference="no no no", hypothesis="no no no", ended=True),
                dict(line=21, de="b " * 14, reference="a blue dog",
                     hypothesis="a dog a dog a dog", ended=False),
            ]
            (run / "indices.json").write_text('{"val":[7,10,21]}', encoding="utf-8")

            def save(group, data):
                path = run / "eval" / group / "B/predictions.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")

            save("val_b1_a0", rows)
            save("test_b1_a0", rows[::-1])  # Test split must be ignored.
            stats = diagnose(run, run)
            self.assertEqual([r["count"] for r in stats], [3, 1, 1, 0, 1])
            self.assertIsNone(stats[3]["BLEU-4"])
            self.assertEqual(stats[1]["length_ratio_13a"], 0)
            self.assertEqual(stats[0]["truncated"], 1)
            self.assertEqual(stats[0]["empty"], 1)
            self.assertEqual(stats[0]["repeated"], 2)
            self.assertEqual(stats[0]["reference_repeated"], 1)
            self.assertEqual(stats[0]["both_repeated"], 1)
            self.assertEqual(stats[0]["hyp_only_repeated"], 1)
            self.assertTrue((run / "diagnostics.csv").read_bytes().startswith(b"\xef\xbb\xbf"))
            with (run / "diagnostic_examples.csv").open(encoding="utf-8-sig") as file:
                self.assertEqual([int(r["line"]) for r in csv.DictReader(file)], [7, 10, 21])
            save("val_b4_a0", rows[::-1])
            with self.assertRaisesRegex(ValueError, "order or count"):
                diagnose(run, run)
            save("val_b4_a0", [dict(rows[0], reference="changed"), *rows[1:]])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                diagnose(run, run)
