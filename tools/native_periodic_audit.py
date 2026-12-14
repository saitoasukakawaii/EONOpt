"""Independent algebraic audit of archived native periodic fit diagnostics.

Does not import or call the production numerical kernel. The supplied
weighted rows are native-reported evidence, not independently rebuilt orbits.
"""
import math


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def finite(x):
    require(type(x) in (int,float) and math.isfinite(x),'nonfinite evidence')
    return float(x)


def vector(x,n):
    require(isinstance(x,list) and len(x)==n,'evidence vector shape')
    return [finite(v) for v in x]


def matrix(x,m,n):
    require(isinstance(x,list) and len(x)==m,'evidence matrix shape')
    return [vector(row,n) for row in x]


def near(a,b,what,rel=2e-8,abs_tol=2e-9):
    require(math.isclose(finite(a),finite(b),rel_tol=rel,abs_tol=abs_tol),what)


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b))


def rank(rows,n):
    # Independent column-pivoted, twice-reorthogonalized MGS.
    # The native implementation uses Householder QR.
    scale=max((abs(x) for row in rows for x in row),default=0.)
    if not scale:
        return 0
    cols=[[row[j]/scale for row in rows] for j in range(n)]
    first=None
    for k in range(min(len(rows),n)):
        pivot=max(range(k,n),key=lambda j:dot(cols[j],cols[j]))
        cols[k],cols[pivot]=cols[pivot],cols[k]
        size=math.sqrt(dot(cols[k],cols[k]))
        if first is None:
            first=size
        if size<=1e-8*first:
            return k
        q=[v/size for v in cols[k]]
        for j in range(k+1,n):
            for _ in range(2):
                a=dot(q,cols[j]);cols[j]=[v-a*w for v,w in zip(cols[j],q)]
    return min(len(rows),n)


def row_costs(request,result,role):
    ex=[x for x in request['experiments'] if x['role']==role]
    key='training' if role=='train' else 'holdout'
    raw=vector(result[key+'_residual'],sum(len(x['observations']) for x in ex))
    costs=result[key+'_costs']
    require(isinstance(costs,list) and len(costs)==len(ex),'experiment cost count')
    start=0
    for spec,c in zip(ex,costs):
        length=len(spec['observations'])
        require(c['name']==spec['name'] and c['rows']==length,'experiment cost layout')
        near(c['objective'],.5*dot(raw[start:start+length],raw[start:start+length]),'experiment objective mismatch')
        start+=length
    near(result[key+'_objective'],.5*dot(raw,raw),'group objective mismatch')
    return raw,len(ex)


def audit(request,result):
    require(request['schema']=='eonopt.native-periodic-request.v1' and
            result['schema']=='eonopt.native-periodic-result.v1','native schema mismatch')
    status=result['status']
    require(status in ('stationary','evaluation_limit','action_limit','iteration_limit','radius_limit'),
            'not a native fit result')
    params=request['parameters'];n=len(params)
    require(0<n<=32 and len(result['parameters'])==n,'parameter count')
    z=vector(result['unit_coordinates'],n);deriv=[];pr=[];pj=[]
    for i,(p,r) in enumerate(zip(params,result['parameters'])):
        require(r['name']==p['name'] and r['unit']==p['unit'],'parameter layout')
        lo,hi=finite(p['lower']),finite(p['upper']);x=finite(r['value'])
        require(lo<hi and lo<=x<=hi and 0<=z[i]<=1,'parameter bounds')
        if p['scale']=='log':
            require(lo>0,'invalid log bound')
            width=math.log(hi)-math.log(lo)
            expected=lo if z[i]==0 else hi if z[i]==1 else math.exp(math.log(lo)+z[i]*width)
            deriv.append(x*width)
        else:
            require(p['scale']=='linear','invalid scale')
            expected=lo+z[i]*(hi-lo);deriv.append(hi-lo)
        near(x,expected,'physical coordinate mismatch')
        if 'prior_mean' in p or 'prior_sd' in p:
            sd=finite(p['prior_sd']);mean=finite(p['prior_mean'])
            require(sd>0 and lo<=mean<=hi,'invalid physical prior')
            pr.append((x-mean)/sd);pj.append(deriv[-1]/sd)
        else:
            pr.append(0.);pj.append(0.)
    for a,b in zip(vector(result['prior_residual'],n),pr):
        near(a,b,'prior residual mismatch')
    for a,b in zip(vector(result['prior_jacobian_diagonal'],n),pj):
        near(a,b,'prior derivative mismatch')
    train,nt=row_costs(request,result,'train')
    held,nh=row_costs(request,result,'holdout')
    require(nt>0 and nh>0 and result['training_experiments']==nt and result['holdout_experiments']==nh,
            'role isolation layout')
    for key,num in [('training_budget',request['training_budget']),('holdout_budget',request['holdout_budget'])]:
        require(type(num) is int and result[key]==num,'budget identity')
    tc,hc=result['training_model_callbacks'],result['holdout_model_callbacks']
    require(type(tc) is int and 0<tc<=request['training_budget'] and tc%nt==0 and
            tc//nt<=request['options']['max_evaluations'] and type(hc) is int and
            hc==nh<=request['holdout_budget'],'callback accounting')
    jac=matrix(result['training_jacobian_unit'],len(train),n)
    prior=.5*dot(pr,pr)
    near(result['prior_objective'],prior,'prior objective mismatch')
    near(result['map_objective'],.5*dot(train,train)+prior,'MAP objective mismatch')
    grad=[math.fsum(row[j]*r for row,r in zip(jac,train))+pr[j]*pj[j] for j in range(n)]
    for a,b in zip(vector(result['unit_gradient'],n),grad):
        near(a,b,'gradient mismatch')
    pg=max(abs(min(g,u) if g>0 else max(g,u-1.)) for g,u in zip(grad,z))
    near(result['projected_gradient'],pg,'projected gradient mismatch')
    if status=='stationary':
        require(pg<=request['options']['gradient_tolerance']+2e-9,'stationarity gate')
    augmented=jac+[[pj[j] if k==j else 0. for k in range(n)] for j in range(n)]
    dr,ar=rank(jac,n),rank(augmented,n)
    require(result['data_rank']==dr and result['augmented_rank']==ar,'independent rank mismatch')
    active=any(u<=1e-8 or u>=1.-1e-8 for u in z)
    cs=result['covariance_status']
    if status!='stationary':
        require(cs=='nonstationary','nonstationary covariance gate')
    elif active:
        require(cs=='active_bound','active bound covariance gate')
    elif ar<n:
        require(cs=='rank_deficient','rank-deficient covariance gate')
    else:
        require(cs in ('available','numerical_failure'),'covariance status mismatch')
    err=None
    if cs=='available':
        c=matrix(result['unit_covariance'],n,n)
        physical=matrix(result['physical_covariance'],n,n)
        h=[[math.fsum(row[i]*row[j] for row in augmented) for j in range(n)] for i in range(n)]
        for i in range(n):
            require(c[i][i]>0 and physical[i][i]>0,'nonpositive variance')
            for j in range(n):
                near(c[i][j],c[j][i],'covariance symmetry',abs_tol=1e-12)
                near(physical[i][j],c[i][j]*deriv[i]*deriv[j],'physical covariance scaling',abs_tol=1e-14)
        err=max(abs(dot(h[i],[c[k][j] for k in range(n)])-float(i==j))
                for i in range(n) for j in range(n))
        require(err<=2e-7 and 0<=finite(result['covariance_inverse_error'])<=1e-7,'inverse covariance residual')
    else:
        require(result['unit_covariance']==[] and result['physical_covariance']==[],'withheld covariance present')
    return {'schema':'eonopt.native-periodic-algebra-audit.v1','status':status,
            'data_rank':dr,'augmented_rank':ar,'projected_gradient':pg,
            'covariance_status':cs,'inverse_error':err,'training_rows':len(train),'holdout_rows':len(held),
            'reported_training_callbacks':tc,'reported_holdout_callbacks':hc,
            'scope':'independent algebraic replay of native-reported rows; no independent orbit or clinical validation'}
