import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from owned_field_benchmark_report import report


def line(ranks, local, velocity=0.25, cells=2595, controls=1000):
    return (f"FSI_OWNED_FIELD_BENCHMARK ranks={ranks} cells={cells} controls={controls} "
            f"max_local_controls={local} input_entry_bytes={local * 16} "
            f"max_setup_seconds=0.01 max_solve_seconds=1.5 final_velocity={velocity} PASS")


class BenchmarkReportTest(unittest.TestCase):
    def test_valid(self):
        result = report("\n".join([line(2, 501), line(1, 1000), line(4, 260)]))
        self.assertEqual([row["ranks"] for row in result["measurements"]], [1, 2, 4])

    def test_invalid(self):
        base = line(1, 1000) + "\n" + line(2, 501) + "\n"
        for bad in ("", line(2, 501), line(4, 249), line(4, 260, 0.9),
                    line(4, 260, float("nan")), line(4, 260, cells=2596),
                    line(4, 260).replace(" PASS", " ranks=4 PASS"),
                    line(4, 260).replace(" PASS", "")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    report(base + bad)


if __name__ == "__main__":
    unittest.main()
