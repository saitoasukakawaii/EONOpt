import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from slurm_campaign import initialize, submit, status, worker, load, parse_sacct, reconcile

class Campaign(unittest.TestCase):
    def test_recover(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            model=p/"model.py"
            model.write_text('import json\nx=json.load(open("parameters.json"))["x"]\njson.dump({"responses":[x*x]},open("responses.json","w"))\n')
            spec={"parameters":["x"],"responses":["y"],"identity":{"solver_revision":"t","configuration_id":"t","data_id":"t","environment_id":"t","seed":1},"command":[sys.executable,"model.py"],"inputs":{"model.py":str(model)},"deterministic":True}
            root=p/"campaign"
            initialize(root,spec,[[1],[2],[3]],2,1,"01:00:00")
            no_query=lambda *a,**k:""
            fake=lambda *a,**k:"123"
            self.assertEqual(submit(root,query=no_query,execute=fake)["indices"],[0,1,2])
            worker(root,0)
            def query(args, **kwargs):
                self.assertIn("--format=JobID%100,State,ExitCode",args)
                return "123_0|COMPLETED|0:0\n123_1|FAILED|1:0\n123_2|RUNNING|0:0\n123_2.batch|RUNNING|0:0\n"
            self.assertEqual([r["state"] for r in status(root,query)["rows"]],["VERIFIED","FAILED","RUNNING"])
            row_lock=root/"rows"/"1"/"controller.lock"
            row_lock.mkdir(parents=True)
            self.assertEqual(status(root,query)["rows"][1]["state"],"LOCKED")
            self.assertFalse(submit(root,True,query,lambda *a,**k:"124")["submitted"])
            row_lock.rmdir()
            self.assertEqual(submit(root,True,query,lambda *a,**k:"124")["indices"],[1])
            self.assertEqual(worker(root,1)["receipt"]["responses"],[4])
            self.assertEqual(parse_sacct("123_1|CANCELLED by 12|0:0\n","123"),{1:"CANCELLED"})
            root2=p/"ambiguous"
            initialize(root2,spec,[[1]],1,1,"01:00:00")
            def broken(*a,**k): raise RuntimeError("lost reply")
            with self.assertRaises(RuntimeError): submit(root2,query=no_query,execute=broken)
            self.assertTrue(status(root2,no_query)["uncertain_submission"])
            with self.assertRaises(RuntimeError): submit(root2,True,no_query,fake)
            intent=load(root2)[0]["submissions"][0]["id"]
            with self.assertRaises(RuntimeError):
                reconcile(root2,intent,"777",lambda *a,**k:"777_0|wrong-name|FAILED\n")
            reconcile(root2,intent,"777",lambda *a,**k:f"777_0|eonopt-{intent}|FAILED\n")
            self.assertFalse(status(root2,lambda *a,**k:"777_0|FAILED|1:0\n")["uncertain_submission"])
            (root2/"points.json").write_text("[[99]]")
            with self.assertRaises(RuntimeError): load(root2)
            model.write_text("# changed model\n")
            with self.assertRaises(RuntimeError): load(root)
if __name__=="__main__":unittest.main()
