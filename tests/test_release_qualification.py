"""Fail-closed qualification gate contract tests; no physical dispatch."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import release_qualification as gate

SHA='a'*40


class GateTests(unittest.TestCase):
    def test_exact_core(self):
        value={'source_sha':SHA,'accepted':True,'results':{k:'success' for k in gate.CORE},'workflow_run':'1'}
        self.assertEqual(gate.core_gate(value,SHA)['source_sha'],SHA)
        for bad in ('source','failed','missing'):
            v=copy.deepcopy(value)
            if bad=='source':
                v['source_sha']='b'*40
            elif bad=='failed':
                v['results']['core']='failure'
            else:
                del v['results']['core']
            with self.assertRaises(ValueError):
                gate.core_gate(v,SHA)

    def test_multi_summary_gates(self):
        value={'schema':'eonopt.synthetic-native-coupled-multi-inverse-acceptance.v1','source_sha':SHA,
               'declared_upstream':gate.UPSTREAM,'truth':[.14,.26],'recovered':[.14,.26],
               'data_rank':2,'data_jacobian_condition':3.,'truth_solver_calls':3,'total_reserved_model_callbacks':134,
               'reported_solver_calls':20,'training_initial':2.,'training_final':.01,
               'holdout_initial':3.,'holdout_final':.02,'physical_covariance':[[1.,.1],[.1,2.]]}
        gate.multi_summary(value,SHA)
        for key,bad in [('source_sha','b'*40),('data_rank',1),('data_jacobian_condition',1e6),
                        ('holdout_final',2.),('reported_solver_calls',135),
                        ('physical_covariance',[[1.,2.],[2.,1.]])]:
            v=copy.deepcopy(value);v[key]=bad
            with self.assertRaises(ValueError):
                gate.multi_summary(v,SHA)


if __name__=='__main__':
    unittest.main()
