"""Independently audit raw native periodic inverse evidence, standard library only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

GRID = [.1, .2, .35, .5, .7, 1.]
TRUTH = [2.3, 11.4]
START = [1.3, 7.5]
SIGMA = [.2, .1, .2, .03, .1, .2]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def response(p, ea, rout):
    r, pa = p
    def elasticity(t):
        t = t % 1.
        a = ((1-math.cos(math.pi*t/.2))/2 if t < .2 else
             (1+math.cos(math.pi*(t-.2)/.3))/2 if t < .5 else 0.)
        return .5+ea*a
    h = [b-a for a,b in zip([0.]+GRID[:-1],GRID)]
    factors = [1/(1+dt*elasticity(t)*(1/r+1/rout)) for dt,t in zip(h,GRID)]
    source = [dt*pa/r*a for dt,a in zip(h,factors)]
    # Explicit affine map: product and sum of tail products rather than
    # invoking the native recurrence or the integration test executable.
    multiplier = math.prod(factors)
    v0 = math.fsum(b*math.prod(factors[j+1:]) for j,b in enumerate(source))/(1-multiplier)
    v = [v0*math.prod(factors[:i+1]) +
         math.fsum(source[j]*math.prod(factors[j+1:i+1]) for j in range(i+1))
         for i in range(len(GRID))]
    pressure = [elasticity(t)*x for t,x in zip(GRID,v)]
    flux = [dt*(pa-x)/r for dt,x in zip(h,pressure)]
    return [v0,.5*v0,pressure[1],flux[2],math.fsum(flux),v[-1]]


def audit(path):
    cases = {'train_initial': (.5,3.), 'train_final': (.5,3.), 'holdout_final': (.7,4.)}
    groups = {key: [] for key in cases}
    with path.open(newline='', encoding='ascii') as stream:
        reader=csv.DictReader(stream)
        require(reader.fieldnames == 'case,index,R,PA,Ea,Rout,predicted,target,sigma,dR,dPA'.split(','),
                'unexpected periodic CSV schema')
        for row in reader:
            require(row['case'] in cases and len(groups[row['case']])<6,'unexpected case or count')
            require(int(row['index']) == len(groups[row['case']]),'unexpected observation order')
            data = {k:float(v) for k,v in row.items() if k not in ('case','index')}
            require(all(math.isfinite(x) for x in data.values()),'nonfinite evidence')
            groups[row['case']].append(data)
    reports={}
    for name,rows in groups.items():
        require(len(rows)==6,'missing observations')
        p=[rows[0]['R'],rows[0]['PA']]
        ea,rout=cases[name]
        require(all([x['R'],x['PA'],x['Ea'],x['Rout']]==p+[ea,rout] for x in rows),
                'inconsistent experiment parameters')
        if name=='train_initial':
            require(p==START,'unexpected initial parameters')
        else:
            require(max(abs(a-b) for a,b in zip(p,TRUTH))<=2e-6,'parameter recovery')
        expected=response(p,ea,rout);target=response(TRUTH,ea,rout)
        maximum=0.
        for i,row in enumerate(rows):
            require(row['sigma']==SIGMA[i],'changed observation sigma')
            require(abs(row['predicted']-expected[i])<=1e-8 and abs(row['target']-target[i])<=1e-8,
                    'independent observation mismatch')
            for j,key in enumerate(('dR','dPA')):
                for step in (1e-4,5e-5):
                    lo=p.copy();hi=p.copy();lo[j]-=step;hi[j]+=step
                    ref=(response(hi,ea,rout)[i]-response(lo,ea,rout)[i])/(2*step*SIGMA[i])
                    error=abs(ref-row[key])/(1+abs(ref))
                    maximum=max(maximum,error)
                    require(error<=2e-7,'independent derivative mismatch')
        residual=[(x['predicted']-x['target'])/x['sigma'] for x in rows]
        cost=.5*math.fsum(x*x for x in residual)
        require(cost>1 if name=='train_initial' else cost<1e-10,'unexpected data objective')
        reports[name]={'parameters':p,'objective':cost,'max_scaled_jacobian_error':maximum}
    require(reports['train_final']['parameters']==reports['holdout_final']['parameters'],
            'holdout parameters differ')
    return {'schema':'eonopt.periodic-inverse-audit.v1','scope':'synthetic smooth fixed-phase BE RC',
            'raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'cases':reports,'passed':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    report=audit(args.raw)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
