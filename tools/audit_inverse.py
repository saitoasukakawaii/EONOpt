#!/usr/bin/env python3
"""Read-only independent audit of schema-1 inverse reports and solver receipts.

Does not import the optimizer, runner, or execute a model. A posterior
precision may be invertible because of its prior even when data rank is low.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), 'duplicate JSON member')
        return result
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric(x, n):
    check(isinstance(x, list) and len(x) == n and all(type(v) in (int,float) and math.isfinite(v) for v in x), 'invalid finite vector')
    return x


def near(a,b,reason,rel=2e-8,abs_=1e-12):
    check(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=rel,abs_tol=abs_),reason)


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b))


def rank_columns(columns):
    """Pivoted reorthogonalized MGS; rank in supplied scaled coordinates."""
    work = [list(v) for v in columns]
    scale = max((math.sqrt(dot(v,v)) for v in work), default=0.)
    pivots = []
    while work:
        i = max(range(len(work)), key=lambda k: dot(work[k],work[k]))
        v = work.pop(i)
        norm = math.sqrt(dot(v,v))
        if norm <= scale*1e-8:
            break
        pivots.append(norm)
        q = [x/norm for x in v]
        for w in work:
            for _ in range(2):
                a = dot(q,w)
                for j in range(len(w)):
                    w[j] -= a*q[j]
    return len(pivots), pivots


def audit(problem_path, root, *, archived_specs=None):
    problem_path, root = Path(problem_path).resolve(), Path(root).resolve()
    config, report = read(problem_path), read(root/'inverse_report.json')
    check(config['schema']==report['schema']==1, 'schema mismatch')
    ps=config['parameters']; names=[p['name'] for p in ps]; n=len(names)
    check(0<n<=32 and len(set(names))==n and report['names']==names,'parameter layout')
    initial=[p['initial'] for p in ps]; x=numeric(report['calibration']['parameters'],n)
    check(report['initial']==initial and all(p['lower']<=v<=p['upper'] for p,v in zip(ps,x)), 'parameter bounds')
    identity=report['identity'];check(identity==read(root/'problem_identity.json') and identity['problem_sha256']==sha(problem_path),'problem identity mismatch')
    experiments={}
    if archived_specs is not None:
        check(isinstance(archived_specs,dict) and
              set(archived_specs)=={e['name'] for e in config['experiments']},
              'archived spec layout mismatch')
    for e in config['experiments']:
        # Keep the original problem bytes and recorded request identities.
        # Only resolve the supplied archived spec files at their new paths.
        path=(problem_path.parent/e['spec']).resolve() if archived_specs is None else Path(archived_specs[e['name']]).resolve(strict=True)
        spec=read(path)
        check(e['name'] not in experiments and identity['specs'][e['name']]==sha(path) and spec['parameters']==names,'spec identity mismatch')
        observed=numeric(e['observed'],len(spec['responses']));sigma=numeric(e['sigma'],len(observed))
        check(all(v>0 for v in sigma),'observation scales')
        experiments[e['name']]=(e,spec)
    train=[e for e in experiments if experiments[e][0]['role']=='train'];held=[e for e in experiments if experiments[e][0]['role']=='holdout']
    check(train and held and len(train)+len(held)==len(experiments),'experiment roles')
    records=report['evaluation_receipts'];check(records==read(root/'progress.json'),'progress/report mismatch')
    lookup={}; unique=set(); calls=0
    for rec in records:
        name=rec['experiment']; e,spec=experiments[name]; key=rec['key']; point=numeric(rec['parameters'],n)
        allowed=('optimization','initial_audit','final_audit','sensitivity_minus','sensitivity_plus') if e['role']=='train' else ('initial_holdout','final_holdout')
        check(rec['purpose'] in allowed,'training/holdout receipt purpose mismatch')
        check(re.fullmatch(r'[0-9a-f]{64}',key) and type(rec['cache_hit']) is bool,'invalid receipt identity')
        folder=root/'evaluations'/key;receipt=read(folder/'success.json');attempt=receipt['attempt']
        check(receipt['status']=='success' and receipt['key']==key and re.fullmatch(r'attempt-[0-9a-f]{32}',attempt),'unsuccessful solver receipt')
        base=folder/attempt; req=read(base/'request.json');raw=base/'responses.json'
        check(digest(req)==key and sha(raw)==receipt['response_sha256'] and req['deterministic'] is True,'request or response hash mismatch')
        check(req['parameters']==dict(zip(names,point)) and req['identity']==spec['identity'] and req['responses']==spec['responses'],'receipt from a different experiment')
        static=dict(req);static.pop('parameters');check(digest(static)==identity['runtime_material'][name],'runtime identity drift')
        values=numeric(read(raw)['responses'],len(e['observed']));check(values==receipt['responses'],'response receipt mismatch')
        residual=[(v-y)/s for v,y,s in zip(values,e['observed'],e['sigma'])]
        near(.5*dot(residual,residual),rec['objective'],'individual objective mismatch')
        index=(rec['purpose'],name,tuple(point))
        if index in lookup:check(lookup[index]==residual,'nondeterministic repeated receipt')
        lookup[index]=residual;unique.add(key);calls+=not rec['cache_hit']
    check(calls==report['actual_solver_calls'],'solver call count mismatch')
    def residual(purpose,group,point):
        return [v for e in group for v in lookup[(purpose,e,tuple(point))]]
    for purpose,group,point,metric in [('initial_audit',train,initial,'data_objective_initial'),('final_audit',train,x,'data_objective_final'),('initial_holdout',held,initial,'holdout_initial'),('final_holdout',held,x,'holdout_final')]:
        y=residual(purpose,group,point);near(.5*dot(y,y),report[metric],metric)
    columns=[];width=[]
    for j,p in enumerate(ps):
        a,b=x[:],x[:];w=p['upper']-p['lower'];h=config['options']['fd_step']*w;width.append(w)
        a[j]=max(p['lower'],x[j]-h);b[j]=min(p['upper'],x[j]+h)
        check(b[j]>a[j],'unrepresentable derivative step')
        ya=residual('sensitivity_minus',train,a);yb=residual('sensitivity_plus',train,b)
        columns.append([(v-u)/(b[j]-a[j]) for u,v in zip(ya,yb)])
    stored=report['physical_weighted_sensitivity_columns'];check(len(stored)==n,'Jacobian shape')
    for a,b in zip(columns,stored):
        for v,w in zip(a,numeric(b,len(a))):near(v,w,'sensitivity mismatch')
    post=report['posterior'];precision=post['precision'];cov=post['covariance']
    check(len(precision)==len(cov)==n,'posterior dimensions')
    for row in precision+cov:numeric(row,n)
    for i in range(n):
        for j in range(n):
            v=dot(columns[i],columns[j])+(1/ps[i]['prior_sd']**2 if i==j else 0.)
            near(v,precision[i][j],'precision mismatch')
            near(cov[i][j],cov[j][i],'covariance asymmetry')
    err=max(abs(dot(precision[i],[cov[k][j] for k in range(n)])-float(i==j)) for i in range(n) for j in range(n))
    check(err<1e-7 and all(cov[i][i]>0 for i in range(n)),'covariance inverse audit')
    y=residual('final_audit',train,x)
    prior=[(v-p['prior_mean'])/p['prior_sd'] for p,v in zip(ps,x)]
    near(.5*(dot(y,y)+dot(prior,prior)),report['calibration']['objective'],'regularized objective mismatch')
    grad=[(dot(c,y)+(v-p['prior_mean'])/p['prior_sd']**2)*w for c,v,p,w in zip(columns,x,ps,width)]
    unit=[(v-p['lower'])/w for p,v,w in zip(ps,x,width)]
    projected=max(abs(g if not ((u<=0 and g>0) or (u>=1 and g<0)) else 0.) for g,u in zip(grad,unit))
    rank,pivots=rank_columns([[w*v for v in c] for c,w in zip(columns,width)])
    return {'schema':1,'verified_receipts':len(records),'unique_evaluations':len(unique),'data_rank':rank,'parameter_count':n,
            'data_rank_relative_threshold':1e-8,'scaled_qr_pivots':pivots,'posterior_inverse_error':err,
            'projected_gradient':projected,'scope':'independent receipt and FD bookkeeping audit; not a coupled adjoint or clinical certificate'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('problem',type=Path);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();result=audit(a.problem,a.root)
    with a.output.open('x',encoding='utf-8') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps(result,allow_nan=False))
