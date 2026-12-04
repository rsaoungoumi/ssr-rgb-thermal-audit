"""Build English presentation assets from the retained audit CSVs; no training."""
from pathlib import Path
import csv
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import fitz
root=Path(__file__).resolve().parents[1]
def read(p):return list(csv.DictReader(open(root/p)))
def table(name,cols,header,rows):
 (root/'tables'/f'{name}.tex').write_text('\\begin{tabular}{'+cols+'}\\toprule\n'+header+' \\\\\\midrule\n'+'\n'.join(' & '.join(map(str,r))+' \\\\' for r in rows)+'\n\\bottomrule\\end{tabular}\n')
pool=read('audit_results/pooled_metrics.csv');fold=read('results/fold_metrics.csv')
rows=[]
for x in pool:
 model=x['model'];ff=[a for a in fold if a['protocol']=='block' and a['model']==model]
 mean=lambda k:np.mean([float(a[k]) for a in ff])
 rows.append([model,f'{mean("f1"):.3f}',f'{float(x["pooled_f1"]):.3f}',f'[{float(x["lo"]):.3f}, {float(x["hi"]):.3f}]',f'{mean("roc_auc"):.3f}',x['fp'],x['fn']])
table('baseline','lrrrrrr','Model & Mean F1 & Pooled F1 & 95\\% interval & Mean AUC & FP & FN',rows)
xs=read('audit_results/display_metrics.csv');names={'full':'Full image','display_mask':'Peripheral mask','all_mask':'Extended mask','centre':'Central crop','masked_centre':'Masked central crop','display_region':'Peripheral regions only'}
rows=[[label]+[f'{float(next(x["mean_f1"] for x in xs if x["model"]==m and x["variant"]==v)):.3f}' for m in ['RGB','IR','Fusion']] for v,label in names.items()]
table('masks','lrrr','Spatial input & RGB & Infrared JPEG & Fusion',rows)
xs=read('audit_results/raw_metrics.csv');names={'RGB':'RGB','JPEG IR':'Infrared JPEG','Brut IR':'Raw infrared','RGB + JPEG IR':'RGB + infrared JPEG','RGB + brut IR':'RGB + raw infrared'}
table('raw','lrrr','Input & Mean F1 & Pooled F1 & Errors',[[names[x['model']],f'{float(x["mean_f1"]):.3f}',f'{float(x["pooled_f1"]):.3f}',x['errors']] for x in xs])
xs=read('audit_results/paired_inference.csv');table('paired','lrrrr','Reference & Corrected & Introduced & $\\Delta F1$ & 95\\% interval',[[x['reference'],x['corrected'],x['introduced'],f'{float(x["delta_f1"]):+.3f}',f'[{float(x["lo"]):+.3f}, {float(x["hi"]):+.3f}]'] for x in xs])
fig,ax=plt.subplots(figsize=(7.2,3.4))
for j,x in enumerate(xs):
 ax.plot([float(x['lo']),float(x['hi'])],[j,j],c='#386987',lw=2);ax.plot(float(x['delta_f1']),j,'o',c='#9e4031')
ax.axvline(0,c='gray',ls='--',lw=1);ax.set_yticks(range(6),[x['full']+' − '+x['reference'] for x in xs]);ax.invert_yaxis();ax.set_xlabel('Pooled-F1 difference (paired block bootstrap)');fig.tight_layout();fig.savefig(root/'audit_results/jei_intervals.pdf');fig.savefig(root/'audit_results/jei_intervals.png',dpi=300);plt.close(fig)
# Recover the plotted image arrays from the existing vector PDF; keep all image data unchanged.
doc=fitz.open(root/'audit_results/mask_examples.pdf');page=doc[0];refs=page.get_images(full=True)
if len(refs)!=12:raise ValueError(f'Expected twelve image panels, got {len(refs)}')
fig,axs=plt.subplots(3,4,figsize=(10,6));titles=['Full display','Peripheral mask','Extended mask','Peripheral regions'];dates=['2023-11-08','2023-11-09','2023-11-11']
for j,ref in enumerate(refs):
 pix=fitz.Pixmap(doc,ref[0]);a=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,pix.n)
 axs[j//4,j%4].imshow(a.squeeze(),cmap='gray',vmin=0,vmax=255);axs[j//4,j%4].axis('off');axs[j//4,j%4].set_title(titles[j%4]+'\n'+dates[j//4],fontsize=9)
fig.tight_layout();fig.savefig(root/'audit_results/jei_masks.pdf');fig.savefig(root/'audit_results/jei_masks.png',dpi=300);plt.close(fig)
def box(ax,x,y,w,h,text,fs=9):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025',fc='#edf2f4',ec='#426479'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fs)
def arrow(ax,x,y,xx,yy):ax.annotate('',(xx,yy),(x,y),arrowprops=dict(arrowstyle='->',color='#426479'))
fig,ax=plt.subplots(figsize=(10,5.4));ax.set(xlim=(0,10),ylim=(0,5.4));ax.axis('off')
box(ax,.2,4.2,2.5,.9,'Original RGB / IR archives\nChecksums and EXIF pairing');box(ax,3.6,4.2,2.8,.9,'633 pairs; fixed fold manifest\n3 dates and 39 time groups');box(ax,7.3,4.2,2.5,.9,'Acquisition coverage\nDate-only control');arrow(ax,2.7,4.65,3.6,4.65);arrow(ax,6.4,4.65,7.3,4.65)
for x,title in [(.2,'Baseline comparisons\nDescriptors → SVM / RF\nCompact feature-fusion CNN'),(3.6,'Spatial-support controls\n6 inputs × 3 modes × 5 folds\n90 SVM fits'),(7.2,'Embedded raw-signal control\n632 matched pairs\n5 inputs × 5 folds = 25 fits')]:
 box(ax,x,2.1,2.6,1.3,title);arrow(ax,5,4.2,x+1.3,3.4)
box(ax,2.2,.2,5.7,1,'Paired held-out predictions → error accounting and pooled F1\n10,000 block bootstrap draws within dates\nConditional uncertainty; no external-field validation')
for x in [1.5,4.9,8.5]:arrow(ax,x,2.1,5,1.2)
fig.tight_layout();fig.savefig(root/'figures/jei_protocol.pdf');fig.savefig(root/'figures/jei_protocol.png',dpi=300);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.2));ax.set(xlim=(0,9),ylim=(0,4.2));ax.axis('off')
for y,title in [(2.65,'RGB: 96 × 96 × 3'),(.9,'JPEG IR: 96 × 96 × 1')]:
 box(ax,.1,y,1.8,1,title);box(ax,2.4,y,3.65,1,'Conv 3×3, 8 + ReLU + MaxPool\nConv 3×3, 16 + ReLU + MaxPool\nConv 3×3, 24 + ReLU + global mean\n24-dimensional representation',fs=8);arrow(ax,1.9,y+.5,2.4,y+.5)
box(ax,6.6,1.6,2.2,1.25,'Concatenate: 48\nDense: 16 + ReLU\nDense: 1 → sigmoid');arrow(ax,6.05,3.15,6.6,2.5);arrow(ax,6.05,1.4,6.6,1.95)
ax.text(4.5,.3,'Adam 0.001; binary cross-entropy on logits; 10 epochs; batch ≤ 32\nNo dropout or pretraining; seeds 100–104 across folds',ha='center',fontsize=9)
fig.tight_layout();fig.savefig(root/'figures/jei_cnn.pdf');fig.savefig(root/'figures/jei_cnn.png',dpi=300)
print('English presentation assets generated from archived outputs.')
