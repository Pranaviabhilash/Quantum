"""Reproduces every number in the revised paper. Run: python experiments.py"""
import json, numpy as np, scipy, sklearn
from scipy import stats
from scipy.optimize import minimize
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

SEEDS=[42,7,123,2024,99]; BUDGETS=[150,300,1000]; N=4; DIM=16
CONFIGS=[(1,2),(2,2),(3,2),(3,1)]          # (ansatz reps, feature-map reps)
BITS=(np.arange(DIM)[:,None]>>np.arange(N))&1
READOUT=BITS[:,0]                           # VQC default: class = measured integer % 2, i.e. qubit 0
H=np.array([[1,1],[1,-1]])/2**.5
HN=np.kron(np.kron(np.kron(H,H),H),H)

def feature_states(X,reps):
    phase=(2*X)@BITS.T
    for i in range(N-1):
        phase+=np.outer(2*(np.pi-X[:,i])*(np.pi-X[:,i+1]),BITS[:,i]^BITS[:,i+1])
    S=np.zeros((len(X),DIM),complex); S[:,0]=1
    for _ in range(reps): S=(S@HN.T)*np.exp(1j*phase)
    return S

def cx(c,t):
    U=np.zeros((DIM,DIM))
    for k in range(DIM): U[k^(((k>>c)&1)<<t),k]=1
    return U
CX=cx(2,3)@cx(1,2)@cx(0,1)                  # linear chain: (0,1) applied first

def ansatz(theta,reps):
    U=np.eye(DIM)
    for layer in range(reps+1):
        R=np.eye(1)
        for q in range(N):
            a=theta[layer*N+q]/2
            R=np.kron([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]],R)
        U=R@U
        if layer<reps: U=CX@U
    return U

def class1_prob(theta,S,reps):
    P=np.abs(S@ansatz(theta,reps).T)**2
    return P@READOUT

def net(w,X):                                # 16-parameter classical network
    hidden=np.tanh(X@w[:12].reshape(4,3))
    return 1/(1+np.exp(-np.clip(hidden@w[12:15]+w[15],-30,30)))

def train(prob,x0,y,budget):
    hist=[]
    def loss(w):
        p=np.clip(prob(w),1e-10,1-1e-10)
        v=-np.mean(y*np.log2(p)+(1-y)*np.log2(1-p)); hist.append(float(v)); return v
    r=minimize(loss,x0,method='COBYLA',options={'maxiter':budget})
    return r.x,hist

def metrics(y,p):
    return dict(acc=float(np.mean(y==p)),prec=float(precision_score(y,p,zero_division=0)),
                rec=float(recall_score(y,p)),f1=float(f1_score(y,p)),
                cm=confusion_matrix(y,p,labels=[0,1]).tolist())

def data(seed):
    d=load_breast_cancer()                    # 0 = malignant, 1 = benign
    a,b,ytr,yte=train_test_split(d.data,d.target,test_size=.25,stratify=d.target,random_state=seed)
    sc=StandardScaler().fit(a); A,B=sc.transform(a),sc.transform(b)
    pca=PCA(N,random_state=seed).fit(A)
    mm=MinMaxScaler((0,np.pi)).fit(pca.transform(A))
    return A,B,mm.transform(pca.transform(A)),mm.transform(pca.transform(B)),ytr,yte,float(pca.explained_variance_ratio_.sum())

def run():
    out={'versions':dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),'seeds':{}}
    for seed in SEEDS:
        A,B,P,Q,ytr,yte,var=data(seed)
        r=dict(variance=var,n_test=len(yte),n_benign=int(yte.sum()),vqc={},net={},classical={})
        for ar,fr in CONFIGS:
            Str,Ste=feature_states(P,fr),feature_states(Q,fr)
            x0=np.random.default_rng(seed).random(N*(ar+1))
            for bud in BUDGETS:
                th,h=train(lambda t:class1_prob(t,Str,ar),x0,ytr,bud)
                m=metrics(yte,(class1_prob(th,Ste,ar)>.5).astype(int)); m.update(evals=len(h),loss=min(h))
                if (ar,fr,seed,bud)==(3,2,42,300): m['history']=h
                r['vqc'][f'{ar},{fr},{bud}']=m
        x0=np.random.default_rng(seed).random(16)
        for bud in BUDGETS:
            w,h=train(lambda w:net(w,P),x0,ytr,bud)
            m=metrics(yte,(net(w,Q)>.5).astype(int)); m.update(evals=len(h)); r['net'][str(bud)]=m
        S,T=feature_states(P,2),feature_states(Q,2)
        K=SVC(kernel='precomputed').fit(np.abs(S.conj()@S.T)**2,ytr)
        r['qsvm']=metrics(yte,K.predict(np.abs(T.conj()@S.T)**2))
        for name,clf,tr,te in [('svm4',SVC(),P,Q),('lr4',LogisticRegression(max_iter=1000),P,Q),
                ('rf4',RandomForestClassifier(100,random_state=seed),P,Q),('svm30',SVC(),A,B),
                ('rf30',RandomForestClassifier(100,random_state=seed),A,B)]:
            r['classical'][name]=metrics(yte,clf.fit(tr,ytr).predict(te))
        out['seeds'][str(seed)]=r; print('seed',seed,'done',flush=True)
    json.dump(out,open('results.json','w'))
    summarize(out)

def summarize(o):
    R=[o['seeds'][str(s)] for s in SEEDS]
    def show(n,v): print(f'{n:14s} {np.mean(v):.3f} +/- {np.std(v,ddof=1):.3f}  {np.round(v,3)}')
    show('variance',[r['variance'] for r in R])
    for k in R[0]['vqc']: show('vqc '+k,[r['vqc'][k]['acc'] for r in R]); print('   evals',[r['vqc'][k]['evals'] for r in R])
    for k in R[0]['net']: show('net '+k,[r['net'][k]['acc'] for r in R])
    show('qsvm',[r['qsvm']['acc'] for r in R])
    for k in R[0]['classical']: show(k,[r['classical'][k]['acc'] for r in R])
    base=R[0]['n_benign']/R[0]['n_test']
    g=lambda k:np.array([r['vqc'][k]['acc'] for r in R])
    q=np.array([r['qsvm']['acc'] for r in R]); s=np.array([r['classical']['svm4']['acc'] for r in R])
    for b in BUDGETS:
        v=g(f'3,2,{b}'); n=np.array([r['net'][str(b)]['acc'] for r in R])
        for name,t in [('vs majority',stats.ttest_1samp(v,base)),('vs qsvm',stats.ttest_rel(v,q)),
                       ('vs svm4',stats.ttest_rel(v,s)),('vs net',stats.ttest_rel(v,n)),('fm1 vs fm2',stats.ttest_rel(g(f'3,1,{b}'),v))]:
            print(b,name,f't={t.statistic:.2f} p={t.pvalue:.5f}')
    t=stats.ttest_rel(q,s); print('qsvm vs svm4',t)
    print('table I',{k:{x:y for x,y in v.items() if x!='history'} for k,v in [('vqc',R[0]['vqc']['3,2,300']),('qsvm',R[0]['qsvm']),*R[0]['classical'].items()]})

if __name__=='__main__': run()
