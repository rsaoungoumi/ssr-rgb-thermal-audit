import argparse, csv, json, platform
from pathlib import Path
import numpy as np
import sklearn, scipy, PIL, matplotlib, torch
from torch import nn
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

def load_pairs(path):
    r,t=(json.loads((path/f'{m}.json').read_text()) for m in ('RGB','IFR'))
    times={x['time']:i for i,x in enumerate(t)}
    assert len(times)==len(t)==len(r) and None not in times
    indices=[times[x['time']] for x in r]
    assert len(set(indices))==len(r)
    assert all(x['y']==t[i]['y'] for x,i in zip(r,indices))
    rgb=np.load(path/'RGB.npz')['images']
    ir=np.load(path/'IFR.npz')['images'][indices][...,None]
    return r,[t[i] for i in indices],rgb,ir

def describe(a):
    x=a.astype(np.float32)/255
    return np.column_stack([v.reshape(len(a),-1) for v in
        (x.mean((1,2)),x.std((1,2)),x.min((1,2)),x.max((1,2)),
         np.abs(np.diff(x,axis=1)).mean((1,2)),np.abs(np.diff(x,axis=2)).mean((1,2)))])

class FusionCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoders=nn.ModuleList([
            nn.Sequential(nn.Conv2d(c,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,24,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            for c in channels])
        self.head=nn.Sequential(nn.Linear(24*len(channels),16),nn.ReLU(),nn.Linear(16,1))
    def forward(self, xs):
        return self.head(torch.cat([f(x) for f,x in zip(self.encoders,xs)],dim=1)).flatten()

def cnn_predict(arrays,y,train,test,seed,epochs):
    torch.manual_seed(seed)
    net=FusionCNN([x.shape[-1] for x in arrays])
    data=[torch.from_numpy(x).permute(0,3,1,2).float()/255 for x in arrays]
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    target=torch.tensor(y,dtype=torch.float32)
    rng=np.random.default_rng(seed)
    for _ in range(epochs):
        order=rng.permutation(train)
        for ix in np.array_split(order, int(np.ceil(len(order)/32))):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(net([x[ix] for x in data]),target[ix])
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net([x[test] for x in data])).numpy()

def measures(y, score, pred):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred),specificity=tn/(tn+fp),f1=f1_score(y,pred),
        roc_auc=roc_auc_score(y,score),ap=average_precision_score(y,score),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def main(a):
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    r,t,rgb,ir=load_pairs(a.prepared)
    y=np.array([x['y'] for x in r])
    dates=np.array([x['time'][:10] for x in r])
    groups=np.array([x['time'][:14]+str(int(x['time'][14:16])//5) for x in r])
    # Reject exact repeats so the comparison never silently splits a duplicated file.
    for rows in (r,t):
        if len({x['sha256'] for x in rows})!=len(rows):
            raise ValueError('Exact duplicates require grouping before fitting.')
    features={'RGB':describe(rgb),'IR':describe(ir)}
    features['Fusion']=np.column_stack(list(features.values()))
    def border(x):
        return np.concatenate([x[:,:12],x[:,-12:]],axis=1)
    features['RGB border']=describe(border(rgb))
    features['IR border']=describe(border(ir))
    features['RGB centre']=describe(rgb[:,24:72,24:72])
    features['IR centre']=describe(ir[:,24:72,24:72])
    svm=make_pipeline(StandardScaler(),SVC(C=2,gamma='scale'))
    rf=RandomForestClassifier(n_estimators=200,min_samples_leaf=2,random_state=42,n_jobs=2)
    models={f'{family} {mode}':(est,features[mode]) for family,est in [('SVM',svm),('RF',rf)] for mode in ('RGB','IR','Fusion')}
    models.update({f'SVM {mode}':(svm,features[mode]) for mode in ('RGB border','IR border','RGB centre','IR centre')})
    models['SVM fusion ANOVA PCA']=(make_pipeline(StandardScaler(),SelectPercentile(f_classif,percentile=75),PCA(n_components=.95),SVC(C=2)),features['Fusion'])
    models['SVM fusion ANOVA']=(make_pipeline(StandardScaler(),SelectPercentile(f_classif,percentile=75),SVC(C=2)),features['Fusion'])
    models['SVM fusion PCA']=(make_pipeline(StandardScaler(),PCA(n_components=.95),SVC(C=2)),features['Fusion'])
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    result=[]
    predictions=[]
    for protocol, split in [('random',StratifiedKFold(5,shuffle=True,random_state=42).split(rgb,y)),
                            ('block',StratifiedGroupKFold(5,shuffle=True,random_state=42).split(rgb,y,groups))]:
        for fold,(tr,te) in enumerate(split):
            assert len(np.unique(y[tr]))==len(np.unique(y[te]))==2
            if protocol=='block':
                assert not set(groups[tr])&set(groups[te])
            print(protocol,fold,len(te),int(y[te].sum()),flush=True)
            def add(name,s,p):
                result.append(dict(protocol=protocol,fold=fold,model=name,n=len(te),**measures(y[te],s,p)))
                predictions.extend(dict(protocol=protocol,fold=fold,model=name,pair=r[i]['time'],group=groups[i],
                    label=int(y[i]),score=float(v),prediction=int(b)) for i,v,b in zip(te,s,p))
            for name,(est,x) in models.items():
                fit=clone(est).fit(x[tr],y[tr])
                s=fit.decision_function(x[te]) if hasattr(fit,'decision_function') else fit.predict_proba(x[te])[:,1]
                add(name,s,fit.predict(x[te]))
            lookup={d:float(y[tr][dates[tr]==d].mean()) for d in set(dates[tr])}
            s=np.array([lookup.get(d,float(y[tr].mean())) for d in dates[te]])
            add('Date control',s,s>=.5)
            for name,arr in [('RGB',[rgb]),('IR',[ir]),('Fusion',[rgb,ir])]:
                s=cnn_predict(arr,y,tr,te,100+fold,a.epochs)
                add(f'CNN {name}',s,s>=.5)
            print('done',flush=True)
    for name,rows in [('fold_metrics',result),('predictions',predictions)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    with (out/'pairs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['timestamp','label','block','rgb','thermal','rgb_sha256','thermal_sha256'])
        for x,z,g in zip(r,t,groups):
            w.writerow([x['time'],x['y'],g,x['name'],z['name'],x['sha256'],z['sha256']])
    (out/'run.json').write_text(json.dumps(dict(epochs=a.epochs,threads=a.threads,python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,scikit_learn=sklearn.__version__,
        scipy=scipy.__version__,pillow=PIL.__version__,matplotlib=matplotlib.__version__,
        split_seed=42,cnn_seeds=list(range(100,105))),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',type=Path,default=Path('prepared'))
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--threads',type=int,default=4)
    main(p.parse_args())
