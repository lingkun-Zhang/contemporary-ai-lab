"""Download, paired sampling and score aggregation using only synthetic inputs."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sacrebleu.metrics import BLEU

from nmt.aggregate import METRICS, MODELS, paired, summarize
from tools.prepare import DATA_REV, MODEL_REV, context_counts, download


class ReplayTests(unittest.TestCase):
    def test_training_contexts(self):
        rows = [dict(de="Er hält ein Sandwich.", en="He is holding a sandwich."),
                dict(de="Sie hält eine Präsentation.", en="She gives a presentation."),
                dict(de="Ein Fahrzeug anhält.", en="A vehicle stops.")]
        counts = {r["noun"]: r for r in context_counts(rows)}
        self.assertEqual(counts["any"]["sentences"], 2)
        self.assertEqual(counts["Sandwich"]["hold"], 1)
        self.assertEqual(counts["Präsentation"]["give"], 1)
        self.assertEqual(counts["Fahrzeug"]["stop"], 0)

    @patch("huggingface_hub.snapshot_download")
    def test_pinned_downloads(self, fetch):
        download()
        data, model = [x.kwargs for x in fetch.call_args_list]
        self.assertEqual((data["repo_type"], data["revision"]), ("dataset", DATA_REV))
        self.assertIn("val.jsonl", data["allow_patterns"])
        self.assertEqual((model["repo_type"], model["revision"]), ("model", MODEL_REV))
        self.assertIn("pytorch_model.bin", model["allow_patterns"])

    def test_shared_draws_cancel_offsetting_noise(self):
        stats = paired("val", "B-U", [[1, 0, 2], [3, 4, 2]])
        self.assertEqual((stats["delta"], stats["lower"], stats["upper"]), (2., 2., 2.))

    @patch("nmt.aggregate.RESAMPLES", 8)
    @patch("tools.prepare.read_split")
    def test_aggregate_and_sentence_order(self, read_split):
        pairs = [{"de": "x " * n, "en": "A blue car drives away."} for n in (5, 10, 12, 14)]
        read_split.return_value = pairs
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = {s: root / str(s) for s in (17, 29, 43)}
            for seed, run in runs.items():
                for m in MODELS:
                    (run / m).mkdir(parents=True)
                    (run / m / "best.json").write_text('{"epoch": 1}', encoding="utf-8")
                    for beam, alpha in [(4, .6), (1, 0)]:
                        folder = run / "eval" / f"val_b{beam}_a{alpha:g}" / m
                        folder.mkdir(parents=True)
                        rows = [dict(line=i, de=r["de"], reference=r["en"], ended=True,
                                     hypothesis=r["en"] if m == "B" else "Bad.")
                                for i, r in enumerate(pairs, 1)]
                        score = BLEU().corpus_score([r["hypothesis"] for r in rows],
                                                    [[r["reference"] for r in rows]]).score
                        info = dict(model=m, count=len(pairs), epoch=1, split="val", beam=beam, alpha=alpha)
                        info.update({k: score if k == "BLEU-4" else 0. for k in METRICS})
                        (folder / "metrics.json").write_text(json.dumps(info), encoding="utf-8")
                        (folder / "predictions.jsonl").write_text(
                            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            summarize(runs, "val", root)
            with (root / "summary.csv").open(encoding="utf-8-sig") as f:
                results = list(csv.DictReader(f))
            self.assertEqual(len(results), 2 * len(MODELS) * len(METRICS))
            with (root / "intervals.csv").open(encoding="utf-8-sig") as f:
                gaps = list(csv.DictReader(f))
            self.assertAlmostEqual(float(next(g for g in gaps if g["contrast"] == "B-U")["delta"]), 100.)
            (folder / "predictions.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows[::-1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "order"):
                summarize(runs, "val", root)
