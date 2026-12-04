import argparse,base64,csv,io,json,subprocess,tempfile
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score
p=argparse.ArgumentParser();p.add_argument('--exiftool',default='exiftool');a=p.parse_args()
root=Path(__file__).resolve().parents[1];out=root/'audit_results'
pairs=list(csv.DictReader(open(root/'results/pairs.csv')));rr=list(csv.DictReader(open(root/'results/predictions.csv')));lookup={x['pair']:x for x in rr if x['protocol']=='block' and x['model']=='SVM RGB'}
command=['perl',a.exiftool] if a.exiftool.endswith('exiftool') and '/' in a.exiftool else [a.exiftool]
with tempfile.TemporaryDirectory() as d:
 d=Path(d)
 with ZipFile(root/'data/IFR.zip') as z:
  for j,r in enumerate(pairs):(d/f'{j:04d}.jpg').write_bytes(z.read(r['thermal']))
 cmd=command+['-j','-b','-RawThermalImage','-Emissivity','-RawThermalImageType','-RawValueMedian','-PlanckR1','-PlanckR2','-PlanckB','-PlanckF','-PlanckO',str(d)]
 proc=subprocess.run(cmd,capture_output=True,check=True);rows=json.loads(proc.stdout)
 images=[];indices=[];meta=[]
 for r in sorted(rows,key=lambda r:r['SourceFile']):
  j=int(Path(r['SourceFile']).stem);encoded=r.pop('RawThermalImage',None);r['timestamp']=pairs[j]['timestamp'];r['file']=pairs[j]['thermal'];r.pop('SourceFile');r['available']=encoded is not None
  if encoded is not None:
   x=np.array(Image.open(io.BytesIO(base64.b64decode(encoded.removeprefix('base64:'))))).astype(np.uint16)
   # Label-free byte-order diagnostic, not physical temperature calibration.
   def tv(t):t=t.astype(float);return np.abs(np.diff(t,axis=0)).mean()+np.abs(np.diff(t,axis=1)).mean()
   r['tv_native']=float(tv(x));r['tv_swapped']=float(tv(x.byteswap()));r['byteswapped']=r['tv_swapped']<r['tv_native']
   if r['byteswapped']:x=x.byteswap()
   r['raw_min']=int(x.min());r['raw_median']=float(np.median(x));r['raw_max']=int(x.max())
   im=Image.fromarray(x.astype(np.float32)).resize((96,96),Image.Resampling.BILINEAR);images.append(np.array(im)[...,None]);indices.append(j)
  meta.append(r)
(out/'raw_metadata.json').write_text(json.dumps(meta,indent=2));idx=np.array(indices);y=np.array([int(pairs[j]['label']) for j in indices]);fold=np.array([int(lookup[pairs[j]['timestamp']]['fold']) for j in indices])
def describe(a):
 x=a.astype(np.float32)
 return np.column_stack([v.reshape(len(x),-1) for v in (x.mean((1,2)),x.std((1,2)),x.min((1,2)),x.max((1,2)),np.abs(np.diff(x,axis=1)).mean((1,2)),np.abs(np.diff(x,axis=2)).mean((1,2)))])
rgb=np.load(root/'prepared/RGB.npz')['images'][idx];t=json.loads((root/'prepared/IFR.json').read_text());times={x['time']:i for i,x in enumerate(t)};jpeg=np.load(root/'prepared/IFR.npz')['images'][[times[pairs[j]['timestamp']] for j in indices]][...,None]
features={'RGB':describe(rgb),'JPEG IR':describe(jpeg),'Brut IR':describe(np.stack(images))};features['RGB + JPEG IR']=np.column_stack([features['RGB'],features['JPEG IR']]);features['RGB + brut IR']=np.column_stack([features['RGB'],features['Brut IR']]);metrics=[];predictions=[]
for m,x in features.items():
 pred=np.zeros(len(y),int);fs=[]
 for k in range(5):
  tr=fold!=k;te=fold==k;fit=make_pipeline(StandardScaler(),SVC(C=2,gamma='scale')).fit(x[tr],y[tr]);pred[te]=fit.predict(x[te]);fs.append(f1_score(y[te],pred[te]))
 for j,q in zip(indices,pred):predictions.append(dict(model=m,timestamp=pairs[j]['timestamp'],label=pairs[j]['label'],fold=lookup[pairs[j]['timestamp']]['fold'],prediction=int(q)))
 metrics.append(dict(model=m,n=len(y),positive=int(sum(y)),negative=int(sum(y==0)),mean_f1=float(np.mean(fs)),pooled_f1=float(f1_score(y,pred)),errors=int(sum(y!=pred))))
for name,rs in [('raw_metrics',metrics),('raw_predictions',predictions)]:
 with open(out/(name+'.csv'),'w') as f:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
(out/'raw.tex').write_text('\\begin{tabular}{lrrr}\\toprule\nEntrée & F1 moyen & F1 réuni & Erreurs \\\\\\midrule\n'+''.join(f"{r['model']} & {r['mean_f1']:.3f} & {r['pooled_f1']:.3f} & {r['errors']} \\\\\n" for r in metrics)+'\\bottomrule\\end{tabular}')
print(json.dumps(dict(available=len(indices),missing=[r['file'] for r in meta if not r['available']],swapped=sum(r.get('byteswapped',False) for r in meta),emissivity=sorted(set(r.get('Emissivity') for r in meta if r.get('Emissivity') is not None)),metrics=metrics),indent=2))
