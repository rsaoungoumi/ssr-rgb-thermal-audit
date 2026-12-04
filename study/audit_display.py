"""Conservative spatial ablations on original JPEGs; not vegetation segmentation."""
import csv,io,json,hashlib,platform
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image,ImageDraw
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score,accuracy_score
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1];out=root/'audit_results';out.mkdir(exist_ok=True)
pairs=list(csv.DictReader(open(root/'results/pairs.csv')));y=np.array([int(x['label']) for x in pairs]);times=[x['timestamp'] for x in pairs]
rr=list(csv.DictReader(open(root/'results/predictions.csv')));lookup={x['pair']:x for x in rr if x['protocol']=='block' and x['model']=='SVM RGB'};fold=np.array([int(lookup[k]['fold']) for k in times])
N=len(y);variants=['full','display_mask','all_mask','centre','masked_centre','display_region']
arr={m:{v:[] for v in variants} for m in ['RGB','IFR']};meta=[];examples=[]
for m in ['RGB','IFR']:
 with ZipFile(root/f'data/{m}.zip') as z:
  for j,p in enumerate(pairs):
   raw=z.read(p['rgb' if m=='RGB' else 'thermal']); im=Image.open(io.BytesIO(raw));w,h=im.size
   if m=='IFR':
    markers=[(tag,len(blob),blob[:10].hex()) for tag,blob in im.applist]
    meta.append(dict(timestamp=p['timestamp'],name=p['thermal'],width=w,height=h,flir_app1=sum(tag=='APP1' and blob.startswith(b'FLIR') for tag,blob in im.applist),app_segments=markers))
   x=np.array(im.convert('RGB' if m=='RGB' else 'L'));display=np.zeros((h,w),bool)
   # Fixed regions in relative coordinates, without labels or estimated symptom positions.
   display[:int(.12*h)]=True;display[int(.88*h):]=True;display[:,int(.86*w):]=True
   total=display.copy();total[int(.33*h):int(.68*h),int(.32*w):int(.68*w)]=True
   masked=x.copy();masked[display]=0;maskedall=x.copy();maskedall[total]=0;only=np.zeros_like(x);only[display]=x[display]
   box=(int(.2*w),int(.15*h),int(.8*w),int(.85*h))
   def crop(a):return a[box[1]:box[3],box[0]:box[2]]
   views=dict(full=x,display_mask=masked,all_mask=maskedall,centre=crop(x),masked_centre=crop(maskedall),display_region=only)
   for v,a in views.items():
    a=np.array(Image.fromarray(a).resize((96,96),Image.Resampling.BILINEAR));arr[m][v].append(a[...,None] if a.ndim==2 else a)
   if m=='IFR' and j==next((k for k,q in enumerate(pairs) if q['timestamp'].startswith(p['timestamp'][:10])),j):examples.append((p['timestamp'][:10],views))
# Six descriptors/channel, identical to the original script.
def describe(a):
 x=a.astype(np.float32)/255
 return np.column_stack([v.reshape(len(a),-1) for v in (x.mean((1,2)),x.std((1,2)),x.min((1,2)),x.max((1,2)),np.abs(np.diff(x,axis=1)).mean((1,2)),np.abs(np.diff(x,axis=2)).mean((1,2)))])
features={m:{v:describe(np.stack(xs)) for v,xs in vv.items()} for m,vv in arr.items()};metrics=[];predictions=[]
for mode in ['RGB','IR','Fusion']:
 for variant in variants:
  x=features['RGB'][variant] if mode=='RGB' else features['IFR'][variant] if mode=='IR' else np.column_stack([features['RGB'][variant],features['IFR'][variant]])
  pred=np.zeros(N,dtype=int);f=[]
  for k in range(5):
   tr=fold!=k;te=fold==k;fit=make_pipeline(StandardScaler(),SVC(C=2,gamma='scale')).fit(x[tr],y[tr]);q=fit.predict(x[te]);pred[te]=q;f.append(f1_score(y[te],q))
   predictions.extend(dict(model=mode,variant=variant,timestamp=times[i],fold=k,label=int(y[i]),prediction=int(v)) for i,v in zip(np.flatnonzero(te),q))
  metrics.append(dict(model=mode,variant=variant,mean_f1=float(np.mean(f)),pooled_f1=float(f1_score(y,pred)),accuracy=float(accuracy_score(y,pred)),errors=int(sum(y!=pred))))
for name,rows in [('display_metrics',metrics),('display_predictions',predictions)]:
 with open(out/(name+'.csv'),'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(out/'jpeg_segments.json').write_text(json.dumps(meta,indent=2));(out/'display_run.json').write_text(json.dumps(dict(n=N,sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version(),flir_app1_images=sum(x['flir_app1']>0 for x in meta),display_mask_fraction=.12+.12+.14*.76,all_mask_additional_fraction=.35*.36,mask_fill=0,folds='Fixed original out-of-fold assignment, block protocol'),indent=2))
labels=['Entier','Affichage masqué','Masque étendu','Centre','Centre masqué','Régions affichage']
body='Vue & RGB & JPEG IR & Fusion \\\\\\midrule\n'
for v,label in zip(variants,labels):body+=label+' & '+' & '.join(f"{next(r['mean_f1'] for r in metrics if r['model']==m and r['variant']==v):.3f}" for m in ['RGB','IR','Fusion'])+' \\\\\n'
(out/'display.tex').write_text('\\begin{tabular}{lrrr}\\toprule\n'+body+'\\bottomrule\\end{tabular}')
fig,axs=plt.subplots(3,4,figsize=(10,6))
for row,(d,views) in enumerate(examples):
 for col,v in enumerate(['full','display_mask','all_mask','display_region']):
  ax=axs[row,col];ax.imshow(views[v],cmap='gray',vmin=0,vmax=255);ax.axis('off');ax.set_title((['Entier','Affichage masqué','Masque étendu','Régions affichage'][col]+'\n'+d.replace(':','-')),fontsize=9)
fig.tight_layout();fig.savefig(out/'mask_examples.pdf');fig.savefig(out/'mask_examples.png',dpi=180)
print(json.dumps(metrics,indent=2))
