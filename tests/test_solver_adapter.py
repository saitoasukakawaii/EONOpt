from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from solver_adapter import patch_json, patch_yaml, metrics_from_text


class Adapter(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(patch_json({"m": [{"R": 1}]}, {"R": 2}, {"R": ["m", 0, "R"]}), {"m": [{"R": 2}]})
        self.assertEqual(patch_yaml("diffusivity: @EONOPT:k@", {"k": 2}), "diffusivity: 2")
        self.assertEqual(metrics_from_text("iterations=4 true_residual=1e-10\nstatus=success\n", ["true_residual"]), [1e-10])
        with self.assertRaises(RuntimeError):
            metrics_from_text("true_residual=1e-10\nstatus=failed\n", ["true_residual"])
        with self.assertRaises(ValueError):
            patch_yaml("@EONOPT:k@ @EONOPT:k@", {"k": 2})


if __name__ == "__main__":
    unittest.main()
