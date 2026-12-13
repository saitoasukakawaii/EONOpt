import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from eonopt_run import batch, run, read_json
from dakota_driver import parse


class Runner(unittest.TestCase):
    def test_explicit_environment_identity(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            model = p / "model.py"
            model.write_text('import json,os\nassert "EONOPT_PRIVATE_TEST" not in os.environ\njson.dump({"responses":[float(os.environ["EONOPT_RUNTIME_TEST"])]},open("responses.json","w"))\n')
            spec = {"parameters": ["x"], "responses": ["y"],
                    "identity": {"solver_revision": "test", "configuration_id": "env", "data_id": "none", "environment_id": "test", "seed": 1},
                    "command": [sys.executable, "model.py"], "inputs": {"model.py": str(model)}, "deterministic": True,
                    "inherit_env": ["PATH", "SYSTEMROOT", "EONOPT_RUNTIME_TEST"]}
            with patch.dict(os.environ, {"EONOPT_RUNTIME_TEST": "2", "EONOPT_PRIVATE_TEST": "secret"}):
                first = run(spec, [1], p / "runs")
            with patch.dict(os.environ, {"EONOPT_RUNTIME_TEST": "3", "EONOPT_PRIVATE_TEST": "secret"}):
                second = run(spec, [1], p / "runs")
            self.assertEqual(first["responses"], [2])
            self.assertEqual(second["responses"], [3])
            self.assertNotEqual(first["key"], second["key"])
            self.assertNotIn("secret", json.dumps(read_json(p / "runs" / first["key"] / first["attempt"] / "request.json")))
            with self.assertRaises(ValueError):
                run({**spec, "environment": {"X": 3}}, [1], p / "runs")

    def test_resume_failure_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            model = p / "model.py"
            model.write_text('import json\nx=json.load(open("parameters.json"))["x"]\nassert x >= 0\njson.dump({"responses":[x*x]},open("responses.json","w"))\n')
            spec = {"parameters": ["x"], "responses": ["y"], "identity": {"solver_revision": "test", "configuration_id": "a", "data_id": "none", "environment_id": "test", "seed": 1}, "command": [sys.executable, "model.py"], "inputs": {"model.py": str(model)}, "deterministic": True}
            first = run(spec, [2], p / "runs")
            self.assertFalse(first["cache_hit"])
            self.assertEqual(first["responses"], [4])
            second = run(spec, [2], p / "runs")
            self.assertTrue(second["cache_hit"])
            self.assertEqual(first["attempt"], second["attempt"])
            rows = batch(spec, [[2], [3], [3]], p / "runs", 2)
            self.assertEqual([r["responses"] for r in rows], [[4], [9], [9]])
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    run(spec, [-1], p / "runs")
            receipts = [read_json(f) for f in (p / "runs").glob("*/attempt-*/receipt.json")]
            self.assertEqual(sum(r["status"] == "failed" for r in receipts), 2)
            model.write_text(model.read_text().replace("x*x", "x*x+1"))
            third = run(spec, [2], p / "runs")
            self.assertNotEqual(third["key"], first["key"])
            self.assertEqual(third["responses"], [5])
            raw = p / "runs" / first["key"] / first["attempt"] / "responses.json"
            model.write_text(model.read_text().replace("x*x+1", "x*x"))
            raw.write_text('{"responses":[999]}')
            with self.assertRaises(RuntimeError):
                run(spec, [2], p / "runs")
            dak = p / "params.in"
            dak.write_text("1 variables\n2 x\n1 functions\n1 ASV_1:y\n0 derivative_variables\n0 analysis_components\n")
            self.assertEqual(parse(dak, spec), [2])
            dak.write_text(dak.read_text().replace("1 ASV", "3 ASV"))
            with self.assertRaises(ValueError):
                parse(dak, spec)


if __name__ == "__main__":
    unittest.main()
