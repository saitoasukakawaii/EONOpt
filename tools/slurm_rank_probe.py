#!/usr/bin/env python3
"""Record actual srun task identities and independently verify rank placement.

Run record once per launched task on a shared filesystem. The subsequent
verify runs outside the step. This is a scheduler placement audit, not
verification of MPI communication, CPU affinity, or solver scaling.
"""
import argparse
import json
import os
from pathlib import Path
import re
import socket


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(env,key):
    value=env.get(key,"")
    require(bool(re.fullmatch(r"[0-9]+",value)), "invalid "+key)
    return int(value)


def record(root,env=None):
    env=os.environ if env is None else env
    task={"job_id":integer(env,"SLURM_JOB_ID"),"step_id":integer(env,"SLURM_STEP_ID"),
          "rank":integer(env,"SLURM_PROCID"),"local_rank":integer(env,"SLURM_LOCALID"),
          "node_id":integer(env,"SLURM_NODEID"),"ntasks":integer(env,"SLURM_NTASKS"),
          "cpus_per_task":integer(env,"SLURM_CPUS_PER_TASK"),"hostname":socket.gethostname()}
    require(task["rank"]<task["ntasks"] and task["ntasks"]>0 and task["cpus_per_task"]>0,
            "invalid task identity")
    # Exclusive creation detects duplicate ranks rather than replacing evidence.
    with (root/("rank-%d.json"%task["rank"])).open("x",encoding="utf-8") as f:
        json.dump(task,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    return task


def verify(root,nodes,per,threads):
    require(type(nodes) is int and nodes>0 and type(per) is int and per>0 and
            type(threads) is int and threads>0,"invalid expected placement")
    count=nodes*per
    require(count<=100000,"placement audit too large")
    expected={"rank-%d.json"%j for j in range(count)}
    actual={p.name for p in root.glob("rank-*.json")}
    require(actual==expected,"rank evidence is missing or duplicated")
    tasks=[];hosts={}
    for j in range(count):
        with (root/("rank-%d.json"%j)).open(encoding="utf-8") as f:
            t=json.load(f)
        require(set(t)=={"job_id","step_id","rank","local_rank","node_id","ntasks","cpus_per_task","hostname"}
                and all(type(t[k]) is int and t[k]>=0 for k in t if k!="hostname")
                and isinstance(t["hostname"],str) and bool(t["hostname"]),
                "invalid rank receipt")
        require(t["rank"]==j and t["ntasks"]==count and t["cpus_per_task"]==threads
                and t["node_id"]<nodes and t["local_rank"]<per,"task layout mismatch")
        hosts.setdefault(t["node_id"],[]).append(t)
        tasks.append(t)
    require(len({(t["job_id"],t["step_id"]) for t in tasks})==1,"mixed job/step receipts")
    require(set(hosts)==set(range(nodes)),"missing node")
    unique_hosts=set()
    for rows in hosts.values():
        names={t["hostname"] for t in rows}
        require(len(rows)==per and len(names)==1 and {t["local_rank"] for t in rows}==set(range(per)),
                "inconsistent host or local rank")
        unique_hosts.update(names)
    require(len(unique_hosts)==nodes,"requested nodes are not distinct reported hosts")
    return {"schema":1,"nodes":nodes,"ranks":count,"tasks_per_node":per,
            "cpus_per_task":threads,"job_id":tasks[0]["job_id"],"step_id":tasks[0]["step_id"],
            "tasks":tasks,"scope":"actual srun task identities; no MPI transport or scaling claim"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("record");q.add_argument("root",type=Path)
    q=sub.add_parser("verify");q.add_argument("root",type=Path)
    q.add_argument("--nodes",type=int,required=True);q.add_argument("--tasks-per-node",type=int,required=True)
    q.add_argument("--cpus-per-task",type=int,required=True)
    a=p.parse_args()
    if a.mode=="record":
        record(a.root)
    else:
        report=verify(a.root,a.nodes,a.tasks_per_node,a.cpus_per_task)
        with (a.root/"placement.json").open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
            f.write("\n")
        print(json.dumps(report,allow_nan=False))


if __name__=="__main__":
    main()
