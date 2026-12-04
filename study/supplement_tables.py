from pathlib import Path
import csv,numpy as np
r=Path(__file__).resolve().parents[1]
def read(p):return list(csv.DictReader(open(r/p)))
def table(n,c,h,rows):
 (r/'tables'/f'{n}.tex').write_text('\\begin{tabular}{'+c+'}\\toprule\n'+h+' \\\\\\midrule\n'+'\n'.join(' & '.join(map(str,x))+' \\\\' for x in rows)+'\n\\bottomrule\\end{tabular}')
xs=read('results/fold_metrics.csv');names=list(dict.fromkeys(x['model'] for x in xs));out=[]
for m in names:
 def avg(p,k):return np.mean([float(x[k]) for x in xs if x['model']==m and x['protocol']==p])
 out.append([m]+[f'{avg(p,k):.3f}' for p,k in [('random','f1'),('random','roc_auc'),('block','f1'),('block','roc_auc'),('block','ap')]])
table('all_metrics','lrrrrr','Configuration & Random F1 & Random AUC & Block F1 & Block AUC & Block AP',out)
xs=read('audit_results/blocks.csv');table('blocks','lrrl','Date & Pairs & Groups & Test counts by fold',[[x['date'].replace(':','-'),x['images'],x['blocks'],x['fold_counts'].strip('[]')] for x in xs])
xs=read('results/predictions.csv');models=[f'{a} {b}' for a in ['SVM','RF','CNN'] for b in ['RGB','IR','Fusion']];dates=['2023:11:08','2023:11:09','2023:11:11'];rows=[]
for m in models:
 n=[sum(x['protocol']=='block' and x['model']==m and x['pair'].startswith(d) and x['label']!=x['prediction'] for x in xs) for d in dates];rows.append([m]+n+[sum(n)])
table('day_errors','lrrrr','Model & 8 Nov. (FN) & 9 Nov. (FP) & 11 Nov. (FP) & Total',rows)
s=(r/'results/date_auc.tex').read_text().replace('Modèle','Model').replace('8 nov. vs 9 nov.','8 vs 9 Nov.').replace('8 nov. vs 11 nov.','8 vs 11 Nov.');(r/'tables/date_auc.tex').write_text(s)
xs=read('audit_results/paired_inference.csv');table('tests','lrrrr','Reference & Corrected & Introduced & Raw $p$ & Holm $p$',[[x['reference'],x['corrected'],x['introduced'],f'{float(x["p_raw"]):.3g}',f'{float(x["p_holm"]):.3g}'] for x in xs])
