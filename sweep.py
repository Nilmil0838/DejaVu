"""Sweep dream settings on development seeds 0-9. Prints only when finished.

Takes about 10 minutes. Run from the project root: python sweep.py
"""
import itertools, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from compare import run
from dejavu.dreams import NightConfig
from dejavu.training import TrainConfig
SEEDS=range(10)
def go(j):
    arm,seed,(h,e,f)=j
    r=run((arm,seed),TrainConfig(total_steps=4000),NightConfig(horizon=h,epsilon=e,real_fraction=f,n_dreams=2000//h))
    return [x["success_rate"] for x in r]
if __name__=="__main__":
    t=time.time()
    confs=[("baseline",(10,.5,0.)),("replay",(10,.5,0.))]+[("dream",c) for c in itertools.product((1,3,10),(.5,1.),(0.,.5))]
    jobs=[(a,s,c) for a,c in confs for s in SEEDS]
    with ProcessPoolExecutor(10) as p: res=np.array(list(p.map(go,jobs))).reshape(len(confs),len(SEEDS),-1)
    rep=res[1].mean(1)
    for (a,c),r in zip(confs,res):
        m=r.mean(1); d=m-rep
        print(f"{a:8} h={c[0]:<2} eps={c[1]} real={c[2]}  mean {m.mean():.3f}  final {r[:,-1].mean():.3f}  vs replay {d.mean():+.3f} (se {d.std(ddof=1)/len(d)**.5:.3f}) better {(d>0).sum()}/10",flush=True)
    print("seconds",round(time.time()-t))
