import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from cardio_inverse_report import audit, load, receipts, HEADER, SCHEMA, PORTS, DT, STEPS


def trace(root, file, cases):
    with (root / file).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for name, slots, p, y in cases:
            for k in range(STEPS):
                for channel, unit in slots:
                    end = (k + 1) * DT
                    start = k * DT if unit == "m3" else end
                    writer.writerow([name, channel, unit, start, end, p, y])


LOG = """CARDIO_INVERSE kind=0d R=1.37 truth_R=1.37 parameter_error=0 initial=1 final=0 heldout=0 mass=0 evaluations=20 PASS
CARDIO_INVERSE kind=1d E_pa=826000 truth_E_pa=826000 parameter_error=0 initial=1 final=0 heldout=0 mass=0 evaluations=20 PASS
CARDIO_INVERSE kind=joint R=1.37 truth_R=1.37 E_pa=826000 truth_E_pa=826000 parameter_error=0 initial=3 final=0 heldout=0 heldout_initial=1 mass=0 junction=0 evaluations=40 model_trials_last=64 PASS
CARDIO_DISCREPANCY levels=2 training=4 heldout=2 raw=2 corrected=0 discrepancy_trace_m6=0 measurement_variance_m6=4e-20 nll=0 PASS
"""


class CardioReceiptTest(unittest.TestCase):
    def fixture(self, root):
        for kind in ("0d", "1d", "joint"):
            name = kind + "_holdout"
            trace(root, kind + ".csv", [(name, SCHEMA[name], 0., 0.)])
        cases = [("discrepancy_train_" + str(i), PORTS, 0., 1e-9)
                 for i in (80, 90, 110, 120)]
        for i in (95, 105):
            cases.extend([("discrepancy_raw_" + str(i), PORTS, 0., 1e-9),
                          ("discrepancy_corrected_" + str(i), PORTS, 1e-9, 1e-9)])
        trace(root, "discrepancy.csv", cases)

    def test_independent_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            result = audit(root, LOG)
            self.assertEqual(set(result["trace_sha256"]), {"0d.csv", "1d.csv", "joint.csv", "discrepancy.csv"})
            with self.assertRaises(ValueError):
                audit(root, LOG.replace("raw=2", "raw=3"))
            with self.assertRaises(ValueError):
                audit(root, LOG.replace("heldout_initial=1", "heldout_initial=0"))
            text = (root / "discrepancy.csv").read_text()
            (root / "discrepancy.csv").write_text(text.replace("discrepancy_train_80", "discrepancy_train_90", 1))
            with self.assertRaises(ValueError):
                audit(root, LOG)

    def test_schema_and_receipt_failures(self):
        with self.assertRaises(ValueError):
            receipts(LOG + LOG)
        with self.assertRaises(ValueError):
            receipts(LOG.replace("PASS", "FAIL", 1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            path = root / "0d.csv"
            path.write_text(path.read_text().replace(",m3,", ",mL,", 1))
            with self.assertRaises(ValueError):
                load(path, {"0d_holdout": SCHEMA["0d_holdout"]})


if __name__ == "__main__":
    unittest.main()
