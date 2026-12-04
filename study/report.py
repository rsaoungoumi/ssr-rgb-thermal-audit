import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('results')
with (out/'fold_metrics.csv').open() as f:
    metrics=defaultdict(list)
    for row in csv.DictReader(f):
        metrics[row['protocol'],row['model']].append(row)
def vals(p,m,k):
    return [float(row[k]) for row in metrics[p,m]]
def avg(p,m,k):
    return mean(vals(p,m,k))
def f1(p,m):
    return avg(p,m,'f1')
def put(name,s):
    (out/f'{name}.tex').write_text(s+'\n')
names=['SVM RGB','SVM IR','SVM Fusion','RF RGB','RF IR','RF Fusion','CNN RGB','CNN IR','CNN Fusion','Date control']
def table(header,rows):
    return '\\begin{tabular}{l'+'r'*(len(header)-1)+'}\\toprule\n'+' & '.join(header)+r'\\\midrule'+'\n'+''.join(' & '.join(row)+r'\\'+'\n' for row in rows)+r'\bottomrule\end{tabular}'
put('main_table',table(['Model','Random F1','Random AUC','Block F1','Block AUC','Block AP'],[
    [m]+[f'{avg(p,m,k):.3f}' for p,k in [('random','f1'),('random','roc_auc'),('block','f1'),('block','roc_auc'),('block','ap')]] for m in names]))
abl=['SVM Fusion','SVM fusion ANOVA','SVM fusion PCA','SVM fusion ANOVA PCA','SVM RGB','SVM RGB centre','SVM RGB border','SVM IR','SVM IR centre','SVM IR border']
put('ablation',table(['Input or feature pipeline','Random F1','Block F1','Block SD','Block AUC'],[
    [m,f'{f1("random",m):.3f}',f'{f1("block",m):.3f}',f'{stdev(vals("block",m,"f1")):.3f}',f'{avg("block",m,"roc_auc"):.3f}'] for m in abl]))
put('errors',table(['Model','TN','FP','FN','TP','Precision','Sensitivity','Specificity'],[
    [m]+[str(int(sum(vals('block',m,k)))) for k in ('tn','fp','fn','tp')]+[f'{avg("block",m,k):.3f}' for k in ('precision','recall','specificity')] for m in names]))
best=max(names[:-1],key=lambda m:f1('block',m))
put('abstract_values',f'The highest mean blocked-fold full-frame F1 was {f1("block",best):.3f} ({best}), while CNN fusion obtained {f1("block","CNN Fusion"):.3f}.')
put('narrative',f'''The highest mean blocked-fold F1 among full-frame image models was {f1('block',best):.3f} ({best}). The corresponding AUC was {avg('block',best,'roc_auc'):.3f} and AP was {avg('block',best,'ap'):.3f}. Table~\\ref{{tab:main}} and Fig.~\\ref{{fig:compare}} summarise the main comparison. For SVM, RF and CNN respectively, the blocked fusion-minus-RGB F1 differences were {f1('block','SVM Fusion')-f1('block','SVM RGB'):+.3f}, {f1('block','RF Fusion')-f1('block','RF RGB'):+.3f} and {f1('block','CNN Fusion')-f1('block','CNN RGB'):+.3f}. The random-to-block change for the fused CNN was {f1('block','CNN Fusion')-f1('random','CNN Fusion'):+.3f}. Changes depend on the model family and fold composition. They do not estimate the error on a new day.''')
put('ablation_text',f'''On blocked folds, the full RGB SVM achieved F1 {f1('block','SVM RGB'):.3f}, compared with {f1('block','SVM RGB centre'):.3f} for the centre and {f1('block','SVM RGB border'):.3f} for the strips. The corresponding thermal values were {f1('block','SVM IR'):.3f}, {f1('block','SVM IR centre'):.3f} and {f1('block','SVM IR border'):.3f}. With full images, the fused SVM obtained F1 {f1('block','SVM Fusion'):.3f} before feature reduction and {f1('block','SVM fusion ANOVA PCA'):.3f} after sequential selection and projection.''')
put('error_text',f'''The fused CNN produced {int(sum(vals('block','CNN Fusion','fn')))} false negatives and {int(sum(vals('block','CNN Fusion','fp')))} false positives over the 633 blocked test predictions. For {best}, the corresponding counts were {int(sum(vals('block',best,'fn')))} and {int(sum(vals('block',best,'fp')))}. The counts describe different error profiles on the same observations and are useful alongside the ranking metrics.''')
fig,axes=plt.subplots(1,2,figsize=(9,4.5),layout='constrained')
for ax,k,title in zip(axes,['f1','roc_auc'],['F1','ROC-AUC']):
    for i,m in enumerate(names):
        for p,d,c,label in [('random',-.15,'#245987','Random pairs'),('block',.15,'#b54c26','5-minute blocks')]:
            scores=vals(p,m,k)
            ax.scatter(scores,[i+d]*len(scores),s=15,c=c,alpha=.4)
            ax.scatter(mean(scores),i+d,s=35,c=c,marker='D',label=label if i==0 else None)
    ax.set_yticks(range(len(names)),names)
    ax.invert_yaxis()
    ax.set_xlim(0,1.035)
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
axes[0].legend(loc='lower left')
fig.savefig(out/'comparison.pdf')
fig.savefig(out/'comparison.svg')
