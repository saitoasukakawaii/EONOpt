"""Independent audit of the pinned synthetic joint-periodic design fixture."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

NAMES = ('shared_R', 'pressure_a', 'pressure_b')
START = (1.3, 7.5, 12.3)
TRUTH = (2.3, 11.4, 8.7)
SIGMA = (.2, .1, .2, .03, .1, .2)
GRID = (.1, .2, .35, .5, .7, 1.)
TRAIN = ((.5, 3., 1, 1.), (.8, 4., 2, .6))
HOLD = ((.65, 2.7, 2, 1.),)
CANDIDATES = {'prospective_a': (.3, 2., 1, 1., 2),
              'prospective_b': (1.1, 5., 2, 1., 1),
              'prospective_c': (.9, 2.2, 1, 1., 1)}
MAX_BYTES = 128 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, tol=2e-7):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b) <= tol*(1+abs(b))


def finite(s):
    value = float(s)
    require(math.isfinite(value), 'nonfinite evidence')
    return value


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def bounded(path):
    with Path(path).open('rb') as stream:
        data = stream.read(MAX_BYTES+1)
    require(len(data) <= MAX_BYTES, 'evidence byte limit')
    return data


def csv_rows(data):
    return list(csv.reader(io.StringIO(data.decode('ascii'), newline=''), strict=True))


def response(p, case):
    """Independent explicit affine-map formula; complex-step compatible."""
    ea, rout, column, _ = case[:4]
    r, pa = p[0], p[column]
    dt = [b-a for a,b in zip((0.,)+GRID[:-1], GRID)]
    def elastance(t):
        t %= 1.
        activation = ((1-math.cos(math.pi*t/.2))/2 if t < .2 else
                      (1+math.cos(math.pi*(t-.2)/.3))/2 if t < .5 else 0.)
        return .5+ea*activation
    e = [elastance(t) for t in GRID]
    a = [1/(1+h*x*(1/r+1/rout)) for h,x in zip(dt,e)]
    b = [h*pa/r*f for h,f in zip(dt,a)]
    v0 = sum(x*math.prod(a[j+1:]) for j,x in enumerate(b))/(1-math.prod(a))
    v = [v0*math.prod(a[:i+1])+sum(b[j]*math.prod(a[j+1:i+1]) for j in range(i+1))
         for i in range(len(a))]
    pressure = [x*y for x,y in zip(e,v)]
    flow = [h*(pa-x)/r for h,x in zip(dt,pressure)]
    return [v0,.5*v0,pressure[1],flow[2],sum(flow),v[-1]]


def scale(p):
    return [p[0]*math.log(4.),10.,10.]


def reference(p, cases, prospective=False):
    residual, jac = [], []
    for case in cases:
        w = math.sqrt(case[3])
        y, target = response(p,case), response(TRUTH,case)
        residual.extend([None if prospective else w*(a-b)/s for a,b,s in zip(y,target,SIGMA)])
        columns = []
        for j,s in enumerate(scale(p)):
            z = list(p); z[j] += 1e-25j
            columns.append([v.imag/1e-25*s*w/noise for v,noise in zip(response(z,case),SIGMA)])
        jac.extend([list(row) for row in zip(*columns)])
    return residual,jac


def information(jac):
    return [[math.fsum(row[i]*row[j] for row in jac) for j in range(3)] for i in range(3)]


def add(a,b):
    return [[x+y for x,y in zip(ar,br)] for ar,br in zip(a,b)]


def covariance(h, p):
    # Independent closed-form symmetric 3x3 adjugate (fixture only).
    a,b,c = h[0]; _,d,e = h[1]; _,_,f = h[2]
    cof = [[d*f-e*e,c*e-b*f,b*e-c*d],
           [c*e-b*f,a*f-c*c,b*c-a*e],
           [b*e-c*d,b*c-a*e,a*d-b*b]]
    det = math.fsum(x*y for x,y in zip(h[0],cof[0]))
    require(a>0 and a*d-b*b>0 and det>0 and math.isfinite(det),'reference information not SPD')
    inv = [[v/det for v in row] for row in cof]
    err = max(abs(math.fsum(h[i][k]*inv[k][j] for k in range(3))-(i==j))
              for i in range(3) for j in range(3))
    require(err<=1e-10,'reference inverse residual')
    s = scale(p)
    physical = [[inv[i][j]*s[i]*s[j] for j in range(3)] for i in range(3)]
    return physical,math.log(det)


def selection(base, candidates, p):
    h=information(base); _,logdet=covariance(h,p)
    pool={name:information(rows) for name,rows in candidates.items()}
    spent=0; steps=[]
    while len(steps)<2:
        scored=[]
        for name,mat in pool.items():
            cost=CANDIDATES[name][4]
            if spent+cost<=2:
                trial=add(h,mat); _,new_logdet=covariance(trial,p)
                gain=new_logdet-logdet
                scored.append((gain/cost,name,gain,trial,new_logdet))
        if not scored: break
        _,name,gain,h,logdet=max(scored,key=lambda x:x[0])
        require(gain>0,'nonpositive candidate gain')
        cost=CANDIDATES[name][4]; spent+=cost; del pool[name]
        steps.append({'name':name,'cost':cost,'logdet_gain':gain})
    cov,_=covariance(h,p)
    return steps,spent,cov


def parse_summary(data):
    rows=csv_rows(data)
    require(len(rows)>=5 and rows[0]==['parameter','initial','truth','recovered'] and rows[4]==['metric','value'], 'summary schema')
    recovered=[]
    for i,row in enumerate(rows[1:4]):
        require(len(row)==4 and row[0]==NAMES[i] and finite(row[1])==START[i] and finite(row[2])==TRUTH[i], 'parameter identity')
        p=finite(row[3]);require(abs(p-TRUTH[i])<=2e-6,'parameter recovery');recovered.append(p)
    values={}
    for row in rows[5:]:
        require(len(row)==2 and row[0] not in values,'duplicate or malformed metric')
        values[row[0]]=row[1]
    keys={'training_initial','training_final','holdout_initial','holdout_final','projected_gradient',
          'training_model_calls','max_scaled_jacobian_error','information_data_rank','information_augmented_rank',
          'information_inverse_error','prospective_model_calls','prospective_spent','prospective_max_scaled_jacobian_error'}
    keys|={f'{prefix}_{i}' for prefix in ('physical_sd','prospective_physical_sd') for i in range(3)}
    keys|={f'{prefix}_{i}_{j}' for prefix in ('physical_cov','prospective_physical_cov') for i in range(3) for j in range(3)}
    keys|={f'{prefix}_{i}' for prefix in ('prospective_selected','prospective_gain') for i in range(2)}
    require(set(values)==keys,'summary metric identity')
    return recovered,values


def audit(summary, raw):
    p,metrics=parse_summary(summary)
    cases={'train_initial':(START,TRAIN,False),'train_final':(p,TRAIN,False),
           'holdout_initial':(START,HOLD,False),'holdout_final':(p,HOLD,False)}
    cases.update({name:(p,(case,),True) for name,case in CANDIDATES.items()})
    groups={name:[] for name in cases}
    rows=csv_rows(raw)
    require(rows and rows[0]==['case','index','weighted_residual','j_R','j_PA','j_PB'],'row evidence schema')
    for row in rows[1:]:
        require(len(row)==6 and row[0] in groups,'unknown evidence case')
        name=row[0];group=groups[name]
        require(row[1]==str(len(group)) and len(group)<6*len(cases[name][1]),'row identity/order')
        r=None if cases[name][2] else finite(row[2])
        require(not cases[name][2] or row[2]=='','prospective residual must be absent')
        group.append((r,[finite(v) for v in row[3:]]))
    results={}; matrices={}; max_error=0.
    for name,(point,condition,prospective) in cases.items():
        rr,jr=reference(point,condition,prospective);group=groups[name]
        require(len(group)==len(rr),'incomplete evidence case')
        for (r,j),r0,j0 in zip(group,rr,jr):
            if not prospective: require(close(r,r0,1e-7),'independent residual mismatch')
            for a,b in zip(j,j0):
                require(close(a,b),'independent Jacobian mismatch')
                max_error=max(max_error,abs(a-b)/(1+abs(b)))
        matrices[name]=[j for _,j in group]
        if not prospective:
            value=.5*math.fsum(r*r for r,_ in group)
            key=name.replace('train_','training_')
            require(close(finite(metrics[key]),value,1e-12),'objective summary mismatch')
            require(value>1. if name.endswith('initial') else value<1e-10,'objective acceptance')
            results[name]=value
    g=max(abs(math.fsum(r*j[k] for r,j in groups['train_final'])) for k in range(3))
    require(g<=1e-8 and 0<=finite(metrics['projected_gradient'])<=1e-8 and close(g,finite(metrics['projected_gradient']),1e-8),'stationarity')
    calls=finite(metrics['training_model_calls'])
    require(calls.is_integer() and 2<=calls<=160 and int(calls)%2==0,'training call budget')
    for name in ('max_scaled_jacobian_error','prospective_max_scaled_jacobian_error'):
        require(0<=finite(metrics[name])<=2e-7,'reported derivative error')
    require(finite(metrics['information_data_rank'])==3 and finite(metrics['information_augmented_rank'])==3 and
            0<=finite(metrics['information_inverse_error'])<=1e-7,'information diagnostics')
    base=matrices['train_final'];cov,_=covariance(information(base),p)
    candidates={name:matrices[name] for name in CANDIDATES}
    selected,spent,planned=selection(base,candidates,p)
    require(len(selected)==2 and [x['name'] for x in selected]==['prospective_b','prospective_c'],'unexpected reference selection')
    require(finite(metrics['prospective_model_calls'])==3 and finite(metrics['prospective_spent'])==spent,'prospective budget')
    for i,step in enumerate(selected):
        require(metrics[f'prospective_selected_{i}']==step['name'] and close(finite(metrics[f'prospective_gain_{i}']),step['logdet_gain']),'selection/gain mismatch')
    for matrix,prefix in ((cov,'physical'),(planned,'prospective_physical')):
        for i in range(3):
            require(close(finite(metrics[f'{prefix}_sd_{i}']),math.sqrt(matrix[i][i])),'SD mismatch')
            for j in range(3):
                require(close(finite(metrics[f'{prefix}_cov_{i}_{j}']),matrix[i][j]),'covariance mismatch')
    body={'schema':'eonopt.joint-periodic-audit.v1','scope':'synthetic fixed-phase BE RC fixture only',
          'summary_sha256':digest(summary),'rows_sha256':digest(raw),'parameters':dict(zip(NAMES,p)),
          'objectives':results,'training_gradient_inf_norm':g,'max_scaled_jacobian_error':max_error,
          'data_rank':3,'physical_covariance':cov,'physical_sd':[math.sqrt(cov[i][i]) for i in range(3)],
          'prospective':{'selection':selected,'spent':spent,'physical_covariance':planned,
                         'physical_sd':[math.sqrt(planned[i][i]) for i in range(3)],'not_acquired_data':True},
          'reported_training_calls':int(calls),'passed':True}
    return dict(body,audit_sha256=digest(canonical(body)))


def publish(path,value):
    data=canonical(value)+b'\n'
    fd,tmp=tempfile.mkstemp(prefix='.joint-audit-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream: stream.write(data)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('summary','rows','output'): parser.add_argument(name,type=Path)
    args=parser.parse_args()
    try:
        require(args.output.resolve() not in (args.summary.resolve(),args.rows.resolve()),'output aliases input')
        result=audit(bounded(args.summary),bounded(args.rows))
        publish(args.output,result)
        print(canonical(result).decode('ascii'))
    except (ValueError,OSError,OverflowError,ZeroDivisionError,csv.Error) as exc:
        parser.exit(1,f'error: {exc}\n')


if __name__=='__main__': main()
