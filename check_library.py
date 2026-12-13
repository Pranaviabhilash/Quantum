"""Seed 42: the library VQC (exact and 1024-shot) against experiments.py, 150 evaluations."""
import numpy as np
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from experiments import data
_,_,P,Q,ytr,yte,_=data(42)
x0=np.random.default_rng(42).random(16)
for name,s in [('library default sampler',None),('1024 shots',StatevectorSampler(default_shots=1024,seed=42))]:
    h=[]
    kw={} if s is None else {'sampler':s}
    m=VQC(feature_map=zz_feature_map(4,reps=2,entanglement='linear'),ansatz=real_amplitudes(4,reps=3,entanglement='linear'),
          optimizer=COBYLA(maxiter=150),initial_point=x0,callback=lambda w,v:h.append(v),**kw)
    m.fit(P,ytr)
    print(name,'test acc',m.score(Q,yte),'best loss',min(h),flush=True)
