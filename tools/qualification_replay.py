"""Bind original and current-auditor release qualification receipts.

This does not execute a model or infer that newer source was simulated.
The caller supplies trusted workflow metadata; digests are not signatures.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

LIMIT=4*1024*1024
CORE={'core','optional-backends','integration','dakota-runtime','slurm-runtime',
      'combined-install','eonsim-kernel-derivatives','eonsim-global-stage',
      'cardio-native-inverse','native-multiscale-inverse','cardio-periodic-inverse'}
FIELDS={'schema','source_sha','core','periodic','multi_coupled',
        'qualified_for_declared_synthetic_scope','production_release_approved',
        'outstanding','scope','qualification_sha256'}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(canonical(value))


def hex_digest(value,n):
    require(isinstance(value,str) and re.fullmatch(r'[0-9a-f]{'+str(n)+r'}',value),
            'invalid source or evidence digest')
    return value


def run_id(value):
    require(isinstance(value,str) and re.fullmatch(r'[1-9][0-9]{0,19}',value),'invalid run ID')
    return value


def read(path):
    def unique(items):
        result=dict(items)
        require(len(result)==len(items),'duplicate receipt key')
        return result
    def invalid(value):
        raise ValueError('invalid receipt constant: '+value)
    with Path(path).open('rb') as f:
        raw=f.read(LIMIT+1)
    require(len(raw)<=LIMIT,'receipt byte limit')
    value=json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)
    return value,sha(raw)


def check(value,source,core_run):
    require(isinstance(value,dict) and set(value)==FIELDS and
            value['schema']=='eonopt.release-qualification.v1','unsupported qualification receipt')
    expected=digest({k:v for k,v in value.items() if k!='qualification_sha256'})
    require(value['qualification_sha256']==expected,'qualification digest mismatch')
    require(value['source_sha']==source,'tested source mismatch')
    require(value['qualified_for_declared_synthetic_scope'] is True and
            value['production_release_approved'] is False,'qualification scope mismatch')
    core=value['core']
    require(core['source_sha']==source and str(core['workflow_run'])==core_run and
            set(core['results'])==CORE and all(x=='success' for x in core['results'].values()),
            'core run identity mismatch')
    require(isinstance(value['outstanding'],list) and bool(value['outstanding']) and
            isinstance(value['scope'],str) and bool(value['scope']),'missing qualification limits')
    for field in ('task_sha256','state_sha256','view_sha256','sample_key'):
        hex_digest(value['periodic'][field],64)
    hex_digest(value['multi_coupled']['acceptance_sha256'],64)
    require(value['multi_coupled']['data_rank']==2,'coupled rank gate')
    return value


def build(source,auditor,core_run,multi_run,exact,reviewed):
    hex_digest(source,40);hex_digest(auditor,40)
    run_id(core_run);run_id(multi_run)
    require(core_run!=multi_run,'core and coupled run IDs must differ')
    original,original_bytes=read(exact)
    current,current_bytes=read(reviewed)
    check(original,source,core_run);check(current,source,core_run)
    require(canonical(original)==canonical(current),'auditors disagree on qualification receipt')
    body={'schema':'eonopt.qualification-replay.v1','tested_source_sha':source,
          'auditor_source_sha':auditor,'core_run_id':core_run,'multi_run_id':multi_run,
          'original_qualification_sha256':original['qualification_sha256'],
          'reviewed_qualification_sha256':current['qualification_sha256'],
          'original_file_sha256':original_bytes,'reviewed_file_sha256':current_bytes,
          'auditors_agree':True,'qualified_for_declared_synthetic_scope':True,
          'auditor_source_tested_by_these_runs':source==auditor,
          'production_release_approved':False,
          'scope':'agreement of original and current audited synthetic evidence; no new physical execution or production approval'}
    return dict(body,replay_sha256=digest(body))


def publish(path,value):
    path=Path(path)
    raw=canonical(value)+b'\n'
    require(len(raw)<=LIMIT,'replay receipt byte limit')
    fd,tmp=tempfile.mkstemp(prefix='.qualification-replay-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(raw);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:
        os.unlink(tmp)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-sha',required=True)
    p.add_argument('--auditor-sha',required=True)
    p.add_argument('--core-run-id',required=True)
    p.add_argument('--multi-run-id',required=True)
    p.add_argument('--exact',type=Path,required=True)
    p.add_argument('--reviewed',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        require(a.output.resolve() not in {a.exact.resolve(),a.reviewed.resolve()},
                'output aliases input receipt')
        result=build(a.source_sha,a.auditor_sha,a.core_run_id,a.multi_run_id,a.exact,a.reviewed)
        publish(a.output,result)
        print(result['replay_sha256'])
    except Exception as exc:
        p.exit(1,f'error: {exc}\n')


if __name__=='__main__':
    main()
