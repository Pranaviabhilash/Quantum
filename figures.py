"""Draws the five figures from results.json."""
import json, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
o=json.load(open('results.json')); R=list(o['seeds'].values())
S=json.load(open('shots.json'))
plt.rcParams.update({'font.size':9,'font.family':'serif','savefig.bbox':'tight','axes.spines.top':False,'axes.spines.right':False})
BASE=90/143
def save(n): plt.savefig(f'../paper/{n}.pdf'); plt.close()
acc=lambda f:np.array([f(r)['acc'] for r in R])
v=lambda k:acc(lambda r:r['vqc'][k])

plt.figure(figsize=(3.4,2.2)); h=o['seeds']['42']['vqc']['3,2,300']['history']
plt.plot(range(1,len(h)+1),h,lw=1); plt.xlabel('COBYLA function evaluation'); plt.ylabel('Cross-entropy loss'); save('fig1')

cm=np.array(o['seeds']['42']['vqc']['3,2,300']['cm']); plt.figure(figsize=(2.5,2.3)); plt.imshow(cm,cmap='Blues')
for i in range(2):
    for j in range(2): plt.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>40 else 'black',fontsize=12)
plt.xticks([0,1],['Malignant','Benign']); plt.yticks([0,1],['Malignant','Benign']); plt.xlabel('Predicted'); plt.ylabel('Actual'); save('fig2')

names=['VQC','QSVM','Net\n(16 par.)','SVM\n(4f)','LogReg\n(4f)','RF\n(4f)','SVM\n(30f)','RF\n(30f)']
vals=[v('3,2,1000'),acc(lambda r:r['qsvm']),acc(lambda r:r['net']['1000'])]+[acc(lambda r,k=k:r['classical'][k]) for k in ['svm4','lr4','rf4','svm30','rf30']]
plt.figure(figsize=(3.4,2.4))
plt.bar(range(8),[a.mean() for a in vals],yerr=[a.std(ddof=1) for a in vals],capsize=2,color=['#c44e52','#dd8452']+['#4c72b0']*6)
plt.axhline(BASE,ls=':',c='k',lw=1,label='majority class (62.9%)'); plt.ylim(0,1.15); plt.legend(frameon=False,fontsize=7)
plt.xticks(range(8),names,fontsize=6.5); plt.ylabel('Test accuracy'); save('fig3')

plt.figure(figsize=(3.4,2.3)); x=np.arange(5)
for a,m,l in [(v('3,2,1000'),'o','VQC, exact'),(np.array(S['3,2,1000']).mean(1),'x','VQC, 1024 shots (mean of 10)'),(vals[1],'s','QSVM'),(vals[2],'^','16-parameter net')]:
    plt.plot(x,a,m,label=l,ms=5)
plt.axhline(BASE,ls=':',c='k',lw=1); plt.xticks(x,['42','7','123','2024','99']); plt.xlabel('Seed'); plt.ylabel('Test accuracy')
plt.ylim(.4,1.02); plt.legend(frameon=False,fontsize=6.5,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.25)); save('fig4')

plt.figure(figsize=(3.4,2.3)); keys=['1,2','2,2','3,2','3,1']
for off,col,lab,get in [(-.2,'#4c72b0','exact, 1000 evals',lambda k:v(k+',1000')),(.2,'#bbbbbb','1024 shots, 150 evals',lambda k:np.array(S[k+',150']).mean(1))]:
    d=[get(k) for k in keys]
    plt.bar(np.arange(4)+off,[a.mean() for a in d],.38,yerr=[a.std(ddof=1) for a in d],capsize=2,color=col,label=lab)
    for i,a in enumerate(d): plt.plot([i+off]*5,a,'k.',ms=3)
plt.axhline(BASE,ls=':',c='k',lw=1); plt.ylim(0,.95); plt.legend(frameon=False,fontsize=7)
plt.xticks(range(4),['ansatz 1\nFM 2','ansatz 2\nFM 2','ansatz 3\nFM 2\n(baseline)','ansatz 3\nFM 1'],fontsize=7); plt.ylabel('Test accuracy'); save('fig5')

from scipy import stats
for a,b in [('1,2','3,2'),('2,2','3,2'),('1,2','2,2')]: print(a,b,stats.ttest_rel(v(b+',1000'),v(a+',1000')))
