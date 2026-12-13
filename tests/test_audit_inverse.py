import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_inverse import audit, digest, sha, rank_columns


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


class AuditTest(unittest.TestCase):
    def fixture(self,root):
        # Independently execute a tiny external linear model. Manufacture a
        # compatible receipt bundle; do not call the production optimizer.
        run=root/'inverse';run.mkdir()
        parameters=[{'name':'x','lower':0.,'upper':2.,'initial':.5,'prior_mean':1.,'prior_sd':2.}]
        initial=[.5];final=[1.];observations=[('train',2.,2.),('holdout',3.,3.)]
        config={'schema':1,'parameters':parameters,'experiments':[], 'options':{'fd_step':.01}}
        identity={'specs':{},'runtime_material':{}};records=[];values={}
        for role,m,target in observations:
            spec={'parameters':['x'],'responses':['y'],'identity':{'configuration_id':role}}
            path=root/(role+'.json');write(path,spec);identity['specs'][role]=sha(path)
            config['experiments'].append({'name':role,'role':role,'spec':path.name,'observed':[target],'sigma':[1.]})
            req={'deterministic':True,'identity':spec['identity'],'responses':spec['responses']}
            identity['runtime_material'][role]=digest(req)
            points=[('initial_audit' if role=='train' else 'initial_holdout',initial),('final_audit' if role=='train' else 'final_holdout',final)]
            if role=='train':points += [('sensitivity_minus',[.98]),('sensitivity_plus',[1.02])]
            for purpose,point in points:
                request={**req,'parameters':{'x':point[0]}};key=digest(request);folder=run/'evaluations'/key
                attempt='attempt-'+'a'*32;base=folder/attempt;base.mkdir(parents=True)
                raw=base/'responses.json'
                proc=subprocess.check_output([sys.executable,'-c','import json,sys; print(json.dumps({"responses":[float(sys.argv[1])*float(sys.argv[2])]}))',str(m),str(point[0])])
                raw.write_bytes(proc);response=json.loads(proc)['responses'];write(base/'request.json',request)
                write(folder/'success.json',{'status':'success','key':key,'attempt':attempt,'response_sha256':sha(raw),'responses':response})
                objective=.5*(response[0]-target)**2;values[purpose]=objective
                records.append({'purpose':purpose,'experiment':role,'parameters':point,'key':key,'cache_hit':False,'objective':objective})
        path=root/'problem.json';write(path,config);identity['problem_sha256']=sha(path)
        report={'schema':1,'names':['x'],'initial':initial,'calibration':{'parameters':final,'objective':0.},'posterior':{'precision':[[4.25]],'covariance':[[1/4.25]]},
                'identity':identity,'evaluation_receipts':records,'actual_solver_calls':len(records),'physical_weighted_sensitivity_columns':[[2.]],
                'data_objective_initial':values['initial_audit'],'data_objective_final':values['final_audit'],'holdout_initial':values['initial_holdout'],'holdout_final':values['final_holdout']}
        write(run/'problem_identity.json',identity);write(run/'progress.json',records);write(run/'inverse_report.json',report)
        return path,run,report

    def test_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            p,r,report=self.fixture(Path(d));result=audit(p,r)
            self.assertEqual(result['data_rank'],1);self.assertEqual(result['verified_receipts'],6)
            self.assertLess(result['posterior_inverse_error'],1e-14);self.assertEqual(result['projected_gradient'],0.)
            report['posterior']['covariance']=[[.9]];write(r/'inverse_report.json',report)
            with self.assertRaises(ValueError):audit(p,r)
            report['posterior']['covariance']=[[1/4.25]];write(r/'inverse_report.json',report)
            raw=next((r/'evaluations').glob('*/attempt-*/responses.json'));raw.write_text('{"responses":[999]}')
            with self.assertRaises(ValueError):audit(p,r)

    def test_rank_is_not_prior_rank(self):
        self.assertEqual(rank_columns([[1.,2.],[2.,4.]])[0],1)
        self.assertEqual(rank_columns([[1.,0.],[0.,1.]])[0],2)
        self.assertEqual(rank_columns([[0.,0.],[0.,0.]])[0],0)


if __name__=='__main__':unittest.main()
