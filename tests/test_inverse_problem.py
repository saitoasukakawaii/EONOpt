import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from inverse_problem import load_problem, execute, render_report, posterior
from slurm_campaign import allocation_flags


class InverseProblemTest(unittest.TestCase):
    def fixture(self, root):
        model = root/"model.py"
        model.write_text(
            "import json,sys\n"
            "p=json.load(open('parameters.json'))\n"
            "x,z=p['x'],p['z']\n"
            "y=[2*x+z,x-2*z] if sys.argv[1]=='train' else [x+3*z,2*x-z]\n"
            "json.dump({'responses':y},open('responses.json','w'))\n",
            encoding="utf-8")
        experiments=[]
        for role,observed in [("train",[3.2,-.4]),("holdout",[3.6,1.6])]:
            spec={"parameters":["x","z"],"responses":["a","b"],"deterministic":True,
                  "command":[sys.executable,"model.py",role],"inputs":{"model.py":str(model)},
                  "identity":{"solver_revision":"linear-v1","configuration_id":role,
                              "data_id":role,"environment_id":"test","seed":1}}
            (root/(role+".json")).write_text(json.dumps(spec),encoding="utf-8")
            experiments.append({"name":role,"role":role,"spec":role+".json",
                                "observed":observed,"sigma":[.1,.2]})
        config={"schema":1,"parameters":[
            {"name":"x","lower":0.,"upper":3.,"initial":.8,"prior_mean":1.,"prior_sd":2.},
            {"name":"z","lower":0.,"upper":3.,"initial":1.1,"prior_mean":1.,"prior_sd":3.}],
            "experiments":experiments,"options":{"budget":65,"iterations":12,"fd_step":1e-4,"gradient_tolerance":1e-7}}
        path=root/"problem.json";path.write_text(json.dumps(config),encoding="utf-8")
        return path,config,model

    def test_actual_process_inverse_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,_,model=self.fixture(root)
            p=load_problem(path)
            report=execute(p,root/"run")
            # Independent 2x2 weighted normal equation, includes prior.
            a,b,d=425.25,150.,200.+1/9
            rhs0=2*3.2*100+(-.4)*25+.25
            rhs1=3.2*100+(-2)*(-.4)*25+1/9
            det=a*d-b*b
            exact=[(d*rhs0-b*rhs1)/det,(a*rhs1-b*rhs0)/det]
            for x,y in zip(report["calibration"]["parameters"],exact):
                self.assertAlmostEqual(x,y,places=7)
            self.assertAlmostEqual(report["posterior"]["covariance"][0][0],d/det,places=10)
            self.assertAlmostEqual(report["posterior"]["covariance"][0][1],-b/det,places=10)
            self.assertLess(report["holdout_final"],report["holdout_initial"])
            self.assertGreater(report["actual_solver_calls"],0)
            render_report(report,root/"report.html")
            self.assertIn("Recovered",(root/"report.html").read_text())
            resumed=execute(p,root/"run")
            self.assertEqual(resumed["actual_solver_calls"],0)
            self.assertEqual(resumed["calibration"],report["calibration"])
            model.write_text(model.read_text()+"\n# changed\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                execute(p,root/"run")

    def test_configuration_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path,cfg,_=self.fixture(root)
            cfg["experiments"][1]["spec"]="train.json"
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):load_problem(path)
        with self.assertRaises(ValueError):posterior([[1.]], [0.])

    def test_resource_profile(self):
        spec={"launcher":["/usr/bin/srun","--nodes=2","--ntasks=8","--ntasks-per-node=4"]}
        resource={"nodes":2,"tasks_per_node":4,"memory_mb":4096,"partition":"compute"}
        self.assertEqual(allocation_flags(spec,8,resource),["--nodes=2","--ntasks-per-node=4","--mem=4096M","--partition=compute"])
        self.assertEqual(allocation_flags({},1,None),[])
        with self.assertRaises(ValueError):allocation_flags(spec,7,resource)
        with self.assertRaises(ValueError):allocation_flags({"launcher":["mpiexec","-n","8"]},8,resource)
        with self.assertRaises(ValueError):allocation_flags(spec,8,{**resource,"partition":"a; bad"})


if __name__=="__main__":
    unittest.main()
