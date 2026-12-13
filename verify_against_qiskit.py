"""Checks the NumPy circuits in experiments.py against Qiskit."""
import numpy as np
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.algorithms import VQC
from experiments import feature_states, ansatz, class1_prob
rng=np.random.default_rng(0); worst=0
for ar,fr in [(1,2),(2,2),(3,2),(3,1)]:
    fm=zz_feature_map(4,reps=fr,entanglement='linear'); an=real_amplitudes(4,reps=ar,entanglement='linear')
    for _ in range(20):
        x=rng.uniform(0,np.pi,4); th=rng.uniform(-3,3,an.num_parameters)
        ref=Statevector(fm.assign_parameters(x).compose(an.assign_parameters(th))).probabilities()
        mine=np.abs(ansatz(th,ar)@feature_states(x[None],fr)[0])**2
        worst=max(worst,np.abs(ref-mine).max())
print('largest probability difference:',worst)
assert worst<1e-10
x=rng.uniform(0,np.pi,(20,4)); th=rng.uniform(-3,3,16)
lib=VQC(feature_map=zz_feature_map(4,reps=2,entanglement='linear'),ansatz=real_amplitudes(4,reps=3,entanglement='linear')).neural_network.forward(x,th)[:,1]
diff=np.abs(lib-class1_prob(th,feature_states(x,2),3)).max()
print('largest difference from the library VQC output:',diff)
assert diff<1e-10
