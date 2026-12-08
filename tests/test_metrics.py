import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from name_classification.metrics import save_plots


class MetricsTests(unittest.TestCase):
    def test_export_keeps_all_seed_histories(self):
        models = {
            "ngram": {"test": {"confusion": [[3, 1], [1, 2]]}},
            "rnn": {"test": {"confusion": [[3, 1], [2, 1]]}},
        }
        point = {"epoch": 1, "training_loss": 1.0, "validation_accuracy": 0.5, "validation_macro_f1": 0.4}
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            save_plots(output, ["A", "B"], models, {("rnn", 42): [point], ("gru", 42): [point]})
            with (output / "learning-curves.csv").open(newline="", encoding="utf-8") as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual([row["model"] for row in records], ["rnn", "gru"])
            self.assertTrue((output / "confusion.png").is_file())


if __name__ == "__main__":
    unittest.main()
