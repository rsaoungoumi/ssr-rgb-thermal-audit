from pathlib import Path
import sys
import fitz
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = Path(sys.argv[1])
out = root / 'figures'
ink, blue, teal, amber = '#162839', '#205f9d', '#087c73', '#98431d'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,
                     'axes.labelcolor':ink,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42})
doc = fitz.open(out/'flir_pairs.pdf')
page = doc[0]
photos = []
for item in page.get_images()[:2]:
    clip = page.get_image_rects(item[0])[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(2,2),clip=clip,alpha=False)
    photos.append(np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3))

def canvas(height):
    fig, ax = plt.subplots(figsize=(9,height))
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.axis('off')
    return fig, ax

def box(ax,x,y,w,h,title,body,color=blue):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.35,rounding_size=1.6',
                                fc='#f3f7fa',ec=color,lw=1.25))
    ax.text(x+w/2,y+.68*h,title,ha='center',va='center',weight='bold',color=color,fontsize=11)
    ax.text(x+w/2,y+.31*h,body,ha='center',va='center',fontsize=9)

def arrow(ax,x,y,u,v):
    ax.annotate('',(u,v),(x,y),arrowprops={'arrowstyle':'-|>','color':'#547083','lw':1.3})

def photo(ax, image, x,y,w,h,label,color):
    tile = ax.inset_axes([x/100,y/100,w/100,h/100])
    tile.imshow(image,aspect='auto')
    tile.axis('off')
    ax.text(x+w/2,y-2,label,ha='center',va='top',color=color,weight='bold',fontsize=10)

def save(fig,name):
    fig.savefig(out/name,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

fig,ax=canvas(4.65)
photo(ax,photos[0],2,72,14,21,'RGB',blue)
photo(ax,photos[1],18,72,14,21,'Thermal JPEG',amber)
arrow(ax,33,82,38,82)
box(ax,39,71,27,23,'Timestamp pairing','633 original FLIR pairs\n3 dates · 39 temporal blocks')
arrow(ax,67,82,72,82)
box(ax,73,71,25,23,'Shared partitions','Pair-level and grouped folds\nDate-only comparator',teal)
ax.plot([85.5,85.5,17,83],[71,62,62,62],alpha=0)
ax.plot([85.5,85.5],[71,63],color='#547083',lw=1.3)
ax.plot([17,85.5],[63,63],color='#547083',lw=1.3)
for x in (17,50,83):
    arrow(ax,x,63,x,54)
box(ax,2,29,30,24,'Full-image baseline','Descriptors → SVM / RF\nTwo encoders → compact CNN')
box(ax,35,29,30,24,'Spatial controls','Mask or crop the JPEG\nRefit SVM on fixed grouped folds',amber)
box(ax,68,29,30,24,'Sensor control','Decode embedded 16-bit counts\nRefit SVM on 632 matched pairs',teal)
for x in (17,50,83):
    arrow(ax,x,28,x,20)
box(ax,2,2,96,17,'Compare held-out decisions','Mean fold metrics · paired errors · conditional block-bootstrap intervals',teal)
save(fig,'jei_protocol.pdf')

fig,ax=canvas(4.6)
from PIL import Image
thermal_gray=np.asarray(Image.fromarray(photos[1]).convert('L'))
photos[1]=np.repeat(thermal_gray[:,:,None],3,axis=2)
for y,im,label,col,depth in [(66,photos[0],'RGB',blue,3),(27,photos[1],'Thermal grayscale',amber,1)]:
    photo(ax,im,1,y,14,24,label,col)
    arrow(ax,15.5,y+12,19,y+12)
    box(ax,20,y+2,16,20,'Input',f'96 × 96 × {depth}',col)
    arrow(ax,37,y+12,40,y+12)
    box(ax,41,y-1,27,26,'Separate encoder','Conv 8 → Conv 16 → Conv 24\nReLU after each convolution',col)
    arrow(ax,69,y+12,72,y+12)
    box(ax,73,y+2,25,20,'Global avg. pool','24 features',col)
ax.text(54.5,58,'2 × 2 max pooling after Conv 8 and Conv 16',ha='center',fontsize=9)
ax.plot([99,101,101,99],[78,78,39,39],color='#547083',lw=1.3,clip_on=False)
ax.plot([101,101],[39,11],color='#547083',lw=1.3,clip_on=False)
arrow(ax,101,11,98,11)
box(ax,3,2,95,17,'Late fusion and classification','Concatenate (48 features)   →   Dense (16) + ReLU   →   Scalar logit   →   Sigmoid',teal)
save(fig,'jei_cnn.pdf')

metrics=pd.read_csv(data/'results/fold_metrics.csv')
print(metrics.protocol.unique())
protocol=next(p for p in metrics.protocol.unique() if p!='random')
families=['SVM','RF','CNN']
names=['RGB','IR','Fusion']
colors=[blue,amber,teal]
fig,axs=plt.subplots(1,2,figsize=(9,3.35),sharey=True,layout='constrained')
for ax,key,label in zip(axs,['f1','roc_auc'],['F1 at the model threshold','ROC AUC across thresholds']):
    for j,family in enumerate(families):
        for i,(name,col) in enumerate(zip(names,colors)):
            v=metrics[(metrics.protocol==protocol)&(metrics.model==f'{family} {name}')][key]
            assert len(v)==5
            y=2-j+(1-i)*.235
            ax.scatter(v,[y]*5,color=col,s=16,alpha=.4,zorder=3)
            ax.scatter(v.mean(),y,color=col,s=43,marker='D',edgecolor='white',lw=.6,zorder=4,label=name if j==0 else None)
    ax.set(xlim=(0,1.03),yticks=[0,1,2],yticklabels=families[::-1],xlabel=label)
    ax.grid(axis='x',alpha=.24)
axs[0].legend(loc='lower left',ncol=3,frameon=False,fontsize=8)
save(fig,'fold_profiles.pdf')

p=pd.read_csv(data/'results/predictions.csv')
p=p[p.protocol.eq(protocol)].copy()
p['date']=p.pair.str[:10]
p['error']=p.label.ne(p.prediction)
dates=['2023:11:08','2023:11:09','2023:11:11']
fig,axs=plt.subplots(1,3,figsize=(9,3.15),sharey=True,layout='constrained')
for ax,date,n,title in zip(axs,dates,[325,163,145],['8 Nov · false negatives','9 Nov · false positives','11 Nov · false positives']):
    for j,family in enumerate(families):
        for i,(name,col) in enumerate(zip(names,colors)):
            v=p[(p.date==date)&(p.model==f'{family} {name}')]
            assert len(v)==n and v.label.nunique()==1
            k=int(v.error.sum())
            y=2-j+(1-i)*.23
            ax.barh(y,100*k/n,height=.18,color=col,label=name if j==0 else None)
            ax.text(100*k/n+1,y,str(k),va='center',fontsize=8)
    ax.set(xlim=(0,62),yticks=[0,1,2],yticklabels=families[::-1],ylim=(-.52,2.48),
           xlabel=f'Error rate (%) · n = {n}',title=title)
    ax.grid(axis='x',alpha=.2)
axs[0].legend(loc='lower right',frameon=False,fontsize=8)
save(fig,'date_error_profiles.pdf')

m=pd.read_csv(data/'audit_results/display_metrics.csv')
variants=['full','display_mask','all_mask','centre','masked_centre','display_region']
labels=['Full JPEG','Peripheral mask','Extended mask','Central crop','Masked central crop','Peripheral regions only']
fig,ax=plt.subplots(figsize=(8.8,3.65),layout='constrained')
for i,(name,col) in enumerate(zip(names,colors)):
    v=m[m.model.eq(name)].set_index('variant').loc[variants,'mean_f1']
    ax.scatter(v,np.arange(6)+(i-1)*.19,c=col,s=40,marker=['o','s','D'][i],label=name)
ax.set(yticks=np.arange(6),yticklabels=labels,xlim=(.82,1.005),xlabel='Mean F1 across grouped folds')
ax.invert_yaxis()
ax.grid(alpha=.22)
ax.legend(loc='upper left',frameon=False,ncol=3,fontsize=9)
save(fig,'spatial_profiles.pdf')
