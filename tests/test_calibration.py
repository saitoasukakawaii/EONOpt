import sys, unittest, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from calibration import calibrate, information_2d, calibrate_pattern, inverse_diagnostics, small_column_svd
from solver_adapter import metrics_from_fsi_trajectory
class Calibration(unittest.TestCase):
    def test_nonlinear(self):
        r=calibrate(lambda x:[x[0]*x[0]-4,x[1]+.2*x[0]-1.4],[1.,.5],[0.,0.],[5.,3.])
        self.assertLess(r["objective"],1e-12);self.assertAlmostEqual(r["parameters"][0],2.,places=5);self.assertAlmostEqual(r["parameters"][1],1.,places=5)
    def test_budget_and_bounds(self):
        r=calibrate(lambda x:[x[0]-5],[.5],[0.],[1.],budget=50)
        self.assertAlmostEqual(r["parameters"][0],1.)
        r=calibrate(lambda x:[x[0]-5],[.5],[0.],[1.],budget=2)
        self.assertEqual(r["reason"],"evaluation_limit");self.assertEqual(r["evaluations"],2)
    def test_information(self):
        self.assertEqual(information_2d([[1,2],[2,4]])["rank"],1)
        self.assertAlmostEqual(information_2d([[1,0],[0,2]])["condition"],4.)
    def test_pattern(self):
        r=calibrate_pattern(lambda x:[x[0]-2,x[1]+1],[1.,0.],[0.,-2.],[4.,2.],budget=160,max_iterations=40)
        self.assertLess(r["objective"],1e-12)
        self.assertEqual(r["reason"],"step_tolerance")
        r=calibrate_pattern(lambda x:[x[0]-1],[.5],[0.],[1.],budget=2)
        self.assertEqual(r["evaluations"],2);self.assertEqual(r["reason"],"evaluation_limit")
    def test_svd_and_posterior(self):
        d=inverse_diagnostics([[2,0],[0,3]],[2,6],[None,None])
        self.assertEqual(d["data_rank"],2)
        self.assertEqual(d["singular_values"],[3,2])
        self.assertAlmostEqual(d["posterior"]["covariance_physical"][0][0],1.)
        self.assertAlmostEqual(d["posterior"]["covariance_physical"][1][1],4.)
        d=inverse_diagnostics([[1,2],[2,4]],[1,1],[None,None])
        self.assertEqual(d["data_rank"],1);self.assertIsNone(d["posterior"])
        d=inverse_diagnostics([[1,2],[2,4]],[1,1],[1,1])
        self.assertEqual(d["data_rank"],1);self.assertEqual(d["augmented_rank"],2)
        self.assertAlmostEqual(d["posterior"]["covariance_physical"][0][0],21/26)
        self.assertAlmostEqual(d["posterior"]["covariance_physical"][1][1],6/26)
        s,_,rank=small_column_svd([[1,0],[1,1e-10]])
        self.assertEqual(rank,1);self.assertAlmostEqual(s[0],math.sqrt(2))
        s,_,rank=small_column_svd([[1,0],[1,.001]])
        self.assertEqual(rank,2);self.assertAlmostEqual(s[1],.001/math.sqrt(2),places=9)
    def test_trajectory(self):
        text="fsi_step=1 position=.1 velocity=.3\nfsi_step=2 position=.2 velocity=.4\nstatus=success\n"
        self.assertEqual(metrics_from_fsi_trajectory(text,["position","velocity"],2),[.1,.3,.2,.4])
        with self.assertRaises(RuntimeError):metrics_from_fsi_trajectory(text,["position"],3)
if __name__=="__main__":unittest.main()
