"""VQC with 1024-shot sampling, 5 data seeds x 10 sampling repeats. Writes shots.json."""
import json, numpy as np
from experiments import *
def one(seed,ar,fr,bud,rep):
    _,_,P,Q,ytr,yte,_=data(seed); Str,Ste=feature_states(P,fr),feature_states(Q,fr)
    g=np.random.default_rng([seed,rep])
    sample=lambda t,S:g.binomial(1024,np.clip(class1_prob(t,S,ar),0,1))/1024
    x0=np.random.default_rng(seed).random(4*(ar+1))
    th,h=train(lambda t:sample(t,Str),x0,ytr,bud)
    return float(np.mean((sample(th,Ste)>.5)==yte))
out={f'{ar},{fr},{b}':[[one(s,ar,fr,b,k) for k in range(10)] for s in SEEDS]
     for ar,fr,b in [(1,2,150),(2,2,150),(3,2,150),(3,1,150),(3,2,300),(3,2,1000)]}
json.dump(out,open('shots.json','w'))
for k,v in out.items():
    a=np.array(v); m=a.mean(1)
    print(k,f'per-seed mean {m.mean():.3f} +/- {m.std(ddof=1):.3f}; single runs range {a.min():.3f}-{a.max():.3f}; sd across repeats {a.std(1,ddof=1).mean():.3f}')
