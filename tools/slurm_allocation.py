"""Validate a requested Slurm allocation using scheduler-provided metadata.

This verifies allocation metadata, not actual MPI host placement. The latter
must be qualified by the native solver on the target cluster.
"""
import re


def allocation_receipt(resources, ranks, threads, index, env):
    if resources is None:
        return None
    def count(key):
        value=env.get(key,'')
        if not re.fullmatch(r'[0-9]+',value):
            raise ValueError('missing or invalid Slurm allocation field '+key)
        return int(value)
    nodes=resources['nodes'];per=resources['tasks_per_node']
    if (count('SLURM_JOB_NUM_NODES')!=nodes or count('SLURM_NTASKS')!=ranks or
        count('SLURM_CPUS_PER_TASK')!=threads or count('SLURM_ARRAY_TASK_ID')!=index):
        raise ValueError('actual Slurm allocation differs from frozen campaign profile')
    layout=env.get('SLURM_TASKS_PER_NODE','')
    if not re.fullmatch(r'\d+(?:\(x\d+\))?(?:,\d+(?:\(x\d+\))?)*',layout):
        raise ValueError('invalid Slurm rank layout')
    counts=[]
    for part in layout.split(','):
        m=re.fullmatch(r'(\d+)(?:\(x(\d+)\))?',part)
        value,repeats=int(m[1]),int(m[2] or 1)
        if value!=per or repeats<1 or len(counts)+repeats>nodes:
            raise ValueError('actual Slurm tasks per node differ from campaign profile')
        counts.extend([value]*repeats)
    if len(counts)!=nodes or sum(counts)!=ranks:
        raise ValueError('incomplete Slurm allocation')
    partition=env.get('SLURM_JOB_PARTITION','')
    if resources['partition'] is not None and partition!=resources['partition']:
        raise ValueError('actual Slurm partition differs from campaign profile')
    if resources['memory_mb'] is not None and count('SLURM_MEM_PER_NODE')!=resources['memory_mb']:
        raise ValueError('actual Slurm node memory differs from campaign profile')
    return {'job_id':count('SLURM_JOB_ID'),'array_index':index,'nodes':nodes,'ranks':ranks,
            'tasks_per_node':counts,'cpus_per_task':threads,'partition':partition,
            'memory_mb_per_node':resources['memory_mb'],'scope':'scheduler allocation metadata only'}
