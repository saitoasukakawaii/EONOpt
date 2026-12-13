from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from solver_adapter import patch_json, patch_yaml, metrics_from_text, metrics_from_fsi_step


class Adapter(unittest.TestCase):
    def test_fsi_accepted_steps(self):
        text="fsi_step=1 position=.1 residual=1e-10\nstep_retry=1 time=.1\nfsi_step=2 position=.2 residual=2e-10\nstatus=success\n"
        self.assertEqual(metrics_from_fsi_step(text,["position","residual"],2),[.2,2e-10])
        with self.assertRaises(RuntimeError):
            metrics_from_fsi_step(text,["position"],1)
        with self.assertRaises(RuntimeError):
            metrics_from_fsi_step(text.replace("fsi_step=2","fsi_step=1"),["position"],2)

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
