import json, sys
from multiprocessing import Pool
from statistics import mean
sys.path[:0]=["walk","draw"]
from reward import reward
from sets import body
def go(a): return reward(body(a[0]),a[1],a[2]) if a[1] else 0.0
if __name__=="__main__":
    from sandbox import run_batch
    from collections import Counter
    from compare import interval
    R=json.load(open("runs/long150/test-150.json")); D=[d for d in json.load(open("walk/sets.json"))["dev"]]
    C=[c for c,_ in Counter(r["code"] for r in R if r["reward"]>.1).most_common()]
    jobs=[(c,n) for c in C for n in (2,3,4,5)]; out=[]
    for k in range(0,len(jobs),32): out+=run_batch([dict(code=c,gait=2*n) for c,n in jobs[k:k+32]])
    sig={j:(None if e or len(s)!=300 else s) for j,(s,e) in zip(jobs,out)}
    todo=[(d["spec"],sig[c,d["spec"][0]],d["best"]) for c in C for d in D]
    with Pool(10) as p: V=p.map(go,todo,chunksize=6)
    T=sorted(((mean(V[i*12:i*12+12]),i) for i in range(len(C))),reverse=True)
    print(len(C),"walking programs, each tried on all 12 bodies. best averages:",[round(t,3) for t,_ in T[:5]],"typical",round(T[len(T)//2][0],3))
    own=[mean(r["reward"] for r in R if r["spec"]==d["spec"]) for d in D]; b=V[T[0][1]*12:T[0][1]*12+12]
    print("model's own average",round(mean(own),3)); print("per body model",[round(v,2) for v in own]); print("per body best single",[round(v,2) for v in b])
    print("difference range",interval([o-v for o,v in zip(own,b)]))
