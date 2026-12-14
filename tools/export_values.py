#!/usr/bin/env python3
"""Convert ordered batch receipts to scalar responses for eonopt_cli sobol-index."""
import argparse
import json
import math
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("batch")
p.add_argument("--response-index",type=int,default=0)
a=p.parse_args()
receipts=json.loads(Path(a.batch).read_text())
if not isinstance(receipts,list) or a.response_index<0:
    raise ValueError("invalid batch or response index")
values=[]
for r in receipts:
    if r["status"]!="success":
        raise ValueError("failed evaluation cannot be analyzed")
    v=r["responses"][a.response_index]
    if type(v) not in (int,float) or not math.isfinite(v):
        raise ValueError("invalid response")
    values.append(v)
for v in values:
    print(format(v,".17g"))
