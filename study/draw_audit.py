from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
root=Path(__file__).resolve().parents[1]
def box(ax,x,y,w,h,text):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.02',fc='#eff4f6',ec='#426479'));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(ax,x,y,xx,yy):ax.annotate('',(xx,yy),(x,y),arrowprops=dict(arrowstyle='->',color='#426479'))
fig,ax=plt.subplots(figsize=(10,5));ax.set(xlim=(0,10),ylim=(0,5));ax.axis('off')
box(ax,.1,3.5,2,1,'Archives RGB / IFR\nMD5 + EXIF + SHA-256');box(ax,3.1,3.5,2.8,1,'633 paires par horodatage\nClasse × date, 39 blocs');arrow(ax,2.1,4,3.1,4)
box(ax,7,3.5,2.8,1,'Partitions communes\nAucune date externe');arrow(ax,5.9,4,7,4)
box(ax,.1,1.5,2.5,1.2,'Images 96 × 96\nRGB 3 canaux\nJPEG IR gris');box(ax,3.2,1.5,2.7,1.2,'6 descripteurs / canal\n18 RGB + 6 IR\nSVM / RF dans chaque pli');box(ax,7,1.5,2.8,1.2,'CNN compact\n2 encodeurs → concaténation\nTête dense 16 → logit');arrow(ax,1.1,3.5,1.1,2.7);arrow(ax,2.6,2.1,3.2,2.1);arrow(ax,5.9,2.1,7,2.1)
box(ax,1.5,.1,7,0.8,'Audit : masques et cadrage, signal brut (632 paires), erreurs appariées, IC par blocs');arrow(ax,4.5,1.5,4.5,.9);arrow(ax,8.4,1.5,8.4,.9)
fig.tight_layout();fig.savefig(root/'figures/audit_pipeline.pdf');fig.savefig(root/'figures/audit_pipeline.png',dpi=180)
fig,ax=plt.subplots(figsize=(9,5));ax.set(xlim=(0,9),ylim=(0,5));ax.axis('off')
for y,title in [(3.2,'RGB : 96 × 96 × 3'),(1.5,'JPEG IR : 96 × 96 × 1')]:
 box(ax,.1,y,1.9,1.1,title);box(ax,2.45,y,3.65,1.1,'Conv 3×3, 8 + ReLU + MaxPool\nConv 3×3, 16 + ReLU + MaxPool\nConv 3×3, 24 + ReLU + moyenne globale\n→ vecteur de 24 composantes');arrow(ax,2,y+.55,2.45,y+.55)
box(ax,6.7,2.3,2.1,1.2,'Concaténation : 48\nDense : 16 + ReLU\nDense : 1 → sigmoïde');arrow(ax,6.1,3.75,6.7,3.2);arrow(ax,6.1,2.05,6.7,2.6)
ax.text(4.5,.7,'Adam 0,001 • BCE sur logits • 10 époques • lots ≤ 32\nGraines 100–104 selon le pli • aucun dropout • aucun pré-entraînement',ha='center',fontsize=10)
fig.tight_layout();fig.savefig(root/'figures/executed_cnn.pdf');fig.savefig(root/'figures/executed_cnn.png',dpi=180)
