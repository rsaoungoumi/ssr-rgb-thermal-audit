"""Descriptive analyses of saved out-of-fold predictions."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('results')
models=['SVM RGB','SVM IR','SVM Fusion','RF RGB','RF IR','RF Fusion','CNN RGB','CNN IR','CNN Fusion']
rows=defaultdict(dict)
with (out/'predictions.csv').open() as f:
    for row in csv.DictReader(f):
        if row['protocol']=='block':
            key=row['fold'],row['pair']
            assert key not in rows[row['model']]
            rows[row['model']][key]=row
assert all(len(rows[m])==633 and rows[m].keys()==rows[models[0]].keys() for m in models)
days=sorted({key[1][:10] for key in rows[models[0]]})

def write(name,head,body):
    (out/f'{name}.tex').write_text(r'\begin{tabular}{l'+'r'*(len(head)-1)+r'}\toprule'+'\n'
        +' & '.join(head)+r'\\\midrule'+'\n'
        +''.join(' & '.join(map(str,row))+r'\\'+'\n' for row in body)+r'\bottomrule\end{tabular}')

day_results=[]
for m in models:
    counts=[]
    for d in days:
        local=[r for (_,stamp),r in rows[m].items() if stamp.startswith(d)]
        counts.append(sum(r['label']!=r['prediction'] for r in local))
    day_results.append([m,*counts,sum(counts)])
write('day_errors',['Model','8 Nov. (FN)','9 Nov. (FP)','11 Nov. (FP)','Total'],day_results)
discord=[]
for family in ('SVM','RF','CNN'):
    for baseline in ('RGB','IR'):
        a,b=rows[f'{family} {baseline}'],rows[f'{family} Fusion']
        ea=np.array([a[k]['prediction']!=a[k]['label'] for k in a])
        eb=np.array([b[k]['prediction']!=b[k]['label'] for k in a])
        discord.append([f'{family}: {baseline} to fusion',int(sum(~ea&~eb)),int(sum(ea&~eb)),
                       int(sum(~ea&eb)),int(sum(ea&eb))])
write('discordance',['Comparison','Both correct','Corrected','Introduced','Both wrong'],discord)

auc=[]
for m in models:
    values=[]
    for d in days[1:]:
        by_fold=[]
        for fold in sorted({k[0] for k in rows[m]}):
            selected=[v for (f,stamp),v in rows[m].items() if f==fold and stamp[:10] in (days[0],d)]
            y=[int(v['label']) for v in selected]
            if len(set(y))==2:
                by_fold.append(roc_auc_score(y,[float(v['score']) for v in selected]))
        assert len(by_fold)==5
        values.append(f'{np.mean(by_fold):.3f}')
    auc.append([m,*values])
write('date_auc',['Model','8 vs 9 Nov.','8 vs 11 Nov.'],auc)

fig,ax=plt.subplots(figsize=(8.5,4.5),layout='constrained')
err=np.array([r[1:4] for r in day_results])/np.array([325,163,145])*100
for i,(d,c) in enumerate(zip(days,['#314f78','#bc6231','#477b64'])):
    ax.barh(np.arange(len(models))+(i-1)*.23,err[:,i],.22,label=d,color=c)
ax.set_yticks(range(len(models)),models)
ax.invert_yaxis()
ax.set_xlabel('Errors within acquisition date (%)')
ax.legend(title='EXIF date')
ax.grid(axis='x',alpha=.2)
fig.savefig(out/'day_errors.pdf')
fig.savefig(out/'day_errors.svg')
