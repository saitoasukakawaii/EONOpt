import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from fsi_action_benchmark import parse_evidence

AUDIT = ("FSI_ACTION_AUDIT regenerated=1 ranks=2 cells=2595 steps=6 matrix_error=0 "
         "gradient_relative=9e-12 replay_error=0 recomputed=9 peak_live_derivative_steps=1 "
         "plan_entries=0 plan_bytes=100 forward_seconds=1 reverse_seconds=2 "
         "max_true_residual=1e-11 max_tolerance_ratio=.9 max_ksp_iterations=4 PASS\n")
RSS = "FSI_RSS max_rank_peak_bytes=200 sum_rank_individual_peak_bytes=390 source=getrusage_linux\n"
class Benchmark(unittest.TestCase):
    def test_receipt(self):
        v=parse_evidence(AUDIT+RSS,2)
        self.assertEqual(v["cells"],2595)
        self.assertEqual(v["max_rank_peak_bytes"],200)
        for text in (AUDIT.replace("plan_entries=0","plan_entries=1")+RSS,
                     AUDIT.replace("ranks=2","ranks=1")+RSS,
                     AUDIT.replace("gradient_relative=9e-12","gradient_relative=nan")+RSS,
                     AUDIT+RSS.replace("390","401"),
                     AUDIT+AUDIT+RSS, AUDIT):
            with self.assertRaises(RuntimeError):parse_evidence(text,2)
if __name__=="__main__":unittest.main()
