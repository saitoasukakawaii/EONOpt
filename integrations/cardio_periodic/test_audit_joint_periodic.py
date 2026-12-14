import csv
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import audit_joint_periodic as a


def encode(rows):
    out=io.StringIO(newline='');csv.writer(out,lineterminator='\n').writerows(rows)
    return out.getvalue().encode('ascii')


def fixture():
    p=a.TRUTH
    specs={'train_initial':(a.START,a.TRAIN,False),'train_final':(p,a.TRAIN,False),
           'holdout_initial':(a.START,a.HOLD,False),'holdout_final':(p,a.HOLD,False)}
    specs.update({name:(p,(case,),True) for name,case in a.CANDIDATES.items()})
    raw=[['case','index','weighted_residual','j_R','j_PA','j_PB']];metrics={};matrices={}
    for name,(point,cases,prospective) in specs.items():
        r,j=a.reference(point,cases,prospective);matrices[name]=j
        raw.extend([[name,i,'' if x is None else x,*row] for i,(x,row) in enumerate(zip(r,j))])
        if not prospective:metrics[name.replace('train_','training_')]=.5*sum(x*x for x in r)
    base=matrices['train_final'];cov,_=a.covariance(a.information(base),p)
    steps,spent,planned=a.selection(base,{name:matrices[name] for name in a.CANDIDATES},p)
    metrics.update(projected_gradient=0.,training_model_calls=16,max_scaled_jacobian_error=0.,
                   information_data_rank=3,information_augmented_rank=3,information_inverse_error=0.,
                   prospective_model_calls=3,prospective_spent=spent,prospective_max_scaled_jacobian_error=0.)
    for i,step in enumerate(steps):
        metrics[f'prospective_selected_{i}']=step['name'];metrics[f'prospective_gain_{i}']=step['logdet_gain']
    for matrix,prefix in ((cov,'physical'),(planned,'prospective_physical')):
        for i in range(3):
            metrics[f'{prefix}_sd_{i}']=math.sqrt(matrix[i][i])
            for j in range(3): metrics[f'{prefix}_cov_{i}_{j}']=matrix[i][j]
    summary=[['parameter','initial','truth','recovered']]+[[n,x,y,y] for n,x,y in zip(a.NAMES,a.START,p)]
    summary += [['metric','value']]+[[k,v] for k,v in metrics.items()]
    return summary,raw


class Tests(unittest.TestCase):
    def test_reference_and_receipt(self):
        s,r=fixture();report=a.audit(encode(s),encode(r))
        self.assertTrue(report['passed'])
        self.assertEqual([x['name'] for x in report['prospective']['selection']],['prospective_b','prospective_c'])
        for actual,expected in zip(report['physical_sd'],[.61596599,1.34904467,.88180517]): self.assertAlmostEqual(actual,expected,places=7)
        for actual,expected in zip(report['prospective']['physical_sd'],[.24875310,.58931534,.33092431]): self.assertAlmostEqual(actual,expected,places=7)
        body=dict(report);key=body.pop('audit_sha256');self.assertEqual(key,a.digest(a.canonical(body)))
        self.assertEqual(report['rows_sha256'],a.digest(encode(r)))

    def test_adjugate(self):
        c,l=a.covariance([[2.,1.,0.],[1.,2.,0.],[0.,0.,4.]],(1/math.log(4),1.,1.))
        self.assertAlmostEqual(c[0][0],2/3);self.assertAlmostEqual(c[0][1],-10/3)
        self.assertAlmostEqual(c[1][1],200/3);self.assertAlmostEqual(c[2][2],25.)
        self.assertAlmostEqual(l,math.log(12.))

    def test_corrupt_raw(self):
        s,r=fixture();r[1][-1]+=1.
        with self.assertRaisesRegex(ValueError,'Jacobian'): a.audit(encode(s),encode(r))
        s,r=fixture();r[-1][2]='0'
        with self.assertRaisesRegex(ValueError,'prospective residual'): a.audit(encode(s),encode(r))
        s,r=fixture();r.pop()
        with self.assertRaisesRegex(ValueError,'incomplete'): a.audit(encode(s),encode(r))

    def test_corrupt_summary(self):
        for key,value in [('physical_cov_0_1',999.),('prospective_gain_0',99.),('prospective_selected_0','holdout'),('training_model_calls',161),('training_final',1.)]:
            s,r=fixture()
            for row in s[5:]:
                if row[0]==key: row[1]=value
            with self.assertRaises(ValueError): a.audit(encode(s),encode(r))
        s,r=fixture();s.append(s[-1])
        with self.assertRaisesRegex(ValueError,'duplicate'): a.audit(encode(s),encode(r))

    def test_atomic_failure(self):
        s,r=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);summary=root/'summary.csv';raw=root/'rows.csv';out=root/'report.json'
            summary.write_bytes(encode(s));raw.write_bytes(encode(r))
            command=[sys.executable,str(Path(a.__file__)),str(summary),str(raw),str(out)]
            result=subprocess.run(command,capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr)
            old=out.read_bytes();raw.write_bytes(encode(r[:-1]));result=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0);self.assertEqual(out.read_bytes(),old)


if __name__=='__main__': unittest.main()
