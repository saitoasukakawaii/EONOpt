from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from calibration import calibrate
from slurm_allocation import allocation_receipt


class ClosureContracts(unittest.TestCase):
    def test_small_step_high_curvature(self):
        f=lambda x:[1000*(x[0]-.500000005)]
        old=calibrate(f,[.5],[0.],[1.],budget=40,tolerance=1e-7)
        new=calibrate(f,[.5],[0.],[1.],budget=40,tolerance=1e-7,min_unit_step=0.)
        self.assertEqual(old['reason'],'stalled');self.assertEqual(new['reason'],'converged')
        self.assertEqual(new['parameters'],[.500000005]);self.assertEqual(new['objective'],0.)
        self.assertLessEqual(new['evaluations'],40)
        with self.assertRaises(ValueError):calibrate(f,[.5],[0.],[1.],min_unit_step=-1.)

    def test_allocation_metadata(self):
        r={'nodes':2,'tasks_per_node':4,'memory_mb':4096,'partition':'compute'}
        env={'SLURM_JOB_NUM_NODES':'2','SLURM_NTASKS':'8','SLURM_CPUS_PER_TASK':'2','SLURM_ARRAY_TASK_ID':'7',
             'SLURM_TASKS_PER_NODE':'4(x2)','SLURM_JOB_PARTITION':'compute','SLURM_MEM_PER_NODE':'4096','SLURM_JOB_ID':'123'}
        self.assertEqual(allocation_receipt(r,8,2,7,env)['tasks_per_node'],[4,4])
        for key,value in [('SLURM_NTASKS','7'),('SLURM_TASKS_PER_NODE','4,3'),('SLURM_TASKS_PER_NODE','4(x3)'),
                          ('SLURM_ARRAY_TASK_ID','8'),('SLURM_MEM_PER_NODE','8192'),('SLURM_JOB_PARTITION','other')]:
            with self.assertRaises(ValueError):allocation_receipt(r,8,2,7,{**env,key:value})
        self.assertIsNone(allocation_receipt(None,1,1,0,{}))


if __name__=='__main__':unittest.main()
