import csv,json,hashlib,platform
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.stats import binomtest
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1] if 'study' in str(Path(__file__)) else Path('work/Dossier_YOUGANG_SAT_FR')
out=root/'audit_results';out.mkdir(exist_ok=True)
rows=list(csv.DictReader(open(root/'results/predictions.csv')))
by={}
for r in rows:
 if r['protocol']=='block': by.setdefault(r['model'],{})[r['pair']]=r
keys=sorted(by['SVM RGB']);n=len(keys); y=np.array([int(by['SVM RGB'][k]['label']) for k in keys]);dates=np.array([k[:10] for k in keys]); groups=np.array([by['SVM RGB'][k]['group'] for k in keys]);unique=sorted(set(groups));G=len(unique)
models=[f'{a} {b}' for a in ['SVM','RF','CNN'] for b in ['RGB','IR','Fusion']]
preds={m:np.array([int(by[m][k]['prediction']) for k in keys]) for m in models}
# Stratified block bootstrap retains the number of blocks within each date.
rng=np.random.default_rng(20261201); B=10000
W=np.zeros((B,G),dtype=np.int32)
for date in sorted(set(dates)):
 ix=[j for j,g in enumerate(unique) if g.startswith(date)]
 draws=rng.integers(0,len(ix),size=(B,len(ix)))
 for b in range(B): W[b,ix]=np.bincount(draws[b],minlength=len(ix))
def counts(p):return np.array([[np.sum((groups==g)&(y==v)&(p==w)) for v,w in [(0,0),(0,1),(1,0),(1,1)]] for g in unique])
def f1(c):return 2*c[...,3]/(2*c[...,3]+c[...,1]+c[...,2])
fs={m:f1(W@counts(p)) for m,p in preds.items()}
metrics=[]
for m,p in preds.items():
 c=counts(p).sum(0);lo,hi=np.quantile(fs[m],[.025,.975]);metrics.append(dict(model=m,n=n,tn=int(c[0]),fp=int(c[1]),fn=int(c[2]),tp=int(c[3]),pooled_f1=float(f1(c)),lo=float(lo),hi=float(hi)))
comparisons=[]
for a in ['SVM','RF','CNN']:
 for mode in ['RGB','IR']:
  ref=a+' '+mode;full=a+' Fusion';p=preds[ref];q=preds[full];b=int(np.sum((p!=y)&(q==y)));c=int(np.sum((p==y)&(q!=y)));pv=binomtest(min(b,c),b+c,.5).pvalue if b+c else 1.
  diff=fs[full]-fs[ref];lo,hi=np.quantile(diff,[.025,.975]);comparisons.append(dict(reference=ref,full=full,corrected=b,introduced=c,p_raw=float(pv),delta_f1=float(f1(counts(q).sum(0))-f1(counts(p).sum(0))),lo=float(lo),hi=float(hi)))
order=np.argsort([r['p_raw'] for r in comparisons]);last=0
for rank,j in enumerate(order):last=max(last,min(1,(len(order)-rank)*comparisons[j]['p_raw']));comparisons[j]['p_holm']=last
blockrows=[]
for d in sorted(set(dates)):
 sizes=[np.sum(groups==g) for g in unique if g.startswith(d)];folds=[int(by['SVM RGB'][k]['fold']) for k in keys if k.startswith(d)]
 blockrows.append(dict(date=d,images=int(sum(sizes)),blocks=len(sizes),minimum=int(min(sizes)),median=float(np.median(sizes)),maximum=int(max(sizes)),fold_counts=[folds.count(j) for j in range(5)]))
for name,rr in [('pooled_metrics',metrics),('paired_inference',comparisons),('blocks',blockrows)]:
 with open(out/(name+'.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
(out/'run.json').write_text(json.dumps(dict(seed=20261201,replicates=B,blocks=G,n=n,numpy=np.__version__,python=platform.python_version(),predictions_sha256=hashlib.sha256((root/'results/predictions.csv').read_bytes()).hexdigest()),indent=2))
def tab(name,cols,body):
 (out/(name+'.tex')).write_text('\\begin{tabular}{'+cols+'}\\toprule\n'+body+'\\bottomrule\\end{tabular}\n')
tab('pooled','lrrr','Modèle & F1 réuni & IC 95\\% bas & IC 95\\% haut \\\\\\midrule\n'+''.join(f"{r['model']} & {r['pooled_f1']:.3f} & {r['lo']:.3f} & {r['hi']:.3f} \\\\\n" for r in metrics))
tab('inference','lrrrrrr','Référence & Corr. & Intr. & $\\Delta F1$ & IC 95\\% & $p$ & $p_H$ \\\\\\midrule\n'+''.join(f"{r['reference']} & {r['corrected']} & {r['introduced']} & {r['delta_f1']:+.3f} & [{r['lo']:+.3f}; {r['hi']:+.3f}] & {r['p_raw']:.3g} & {r['p_holm']:.3g} \\\\\n" for r in comparisons))
tab('blocks','lrrrrl','Date & Images & Blocs & Min. & Médiane--max. & Test par pli 0--4 \\\\\\midrule\n'+''.join(f"{r['date'].replace(':','-')} & {r['images']} & {r['blocks']} & {r['minimum']} & {r['median']:g}--{r['maximum']} & {','.join(map(str,r['fold_counts']))} \\\\\n" for r in blockrows))
fig,ax=plt.subplots(figsize=(7,3.5));a=np.arange(6)
for j,r in enumerate(comparisons):ax.plot([r['lo'],r['hi']],[j,j],color='#326783',lw=2);ax.plot(r['delta_f1'],j,'o',color='#a13c27')
ax.axvline(0,color='gray',ls='--');ax.set_yticks(a,[r['full']+' − '+r['reference'] for r in comparisons]);ax.invert_yaxis();ax.set_xlabel('Différence de F1 réuni — bootstrap apparié par blocs');fig.tight_layout();fig.savefig(out/'paired_intervals.pdf');fig.savefig(out/'paired_intervals.png',dpi=200)
print(json.dumps(dict(blocks=blockrows,comparisons=comparisons),indent=2))
