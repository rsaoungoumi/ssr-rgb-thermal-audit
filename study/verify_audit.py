"""Check cross-artifact counts and pairing for the released audit outputs."""
from pathlib import Path
import csv,json
r=Path(__file__).resolve().parents[1]
def read(p):return list(csv.DictReader(open(r/p)))
p=read('results/predictions.csv');assert len(p)==21522
assert len(read('results/fold_metrics.csv'))==170
m=read('audit_results/display_metrics.csv');assert len(m)==18
q=read('audit_results/display_predictions.csv');assert len(q)==18*633
assert all(len({x['timestamp'] for x in q if x['model']==a and x['variant']==b})==633 for a in ['RGB','IR','Fusion'] for b in {x['variant'] for x in q})
z=read('audit_results/raw_predictions.csv');assert len(z)==5*632
sets=[{x['timestamp'] for x in z if x['model']==m} for m in {x['model'] for x in z}];assert all(x==sets[0] for x in sets)
assert len(read('audit_results/raw_metrics.csv'))==5
assert sum(int(x['blocks']) for x in read('audit_results/blocks.csv'))==39
assert len(read('audit_results/paired_inference.csv'))==6
assert all(0<=float(x['p_raw'])<=float(x['p_holm'])<=1 for x in read('audit_results/paired_inference.csv'))
print('OK: 21 522 predictions; 170 fold metrics; 18 display configurations; 632 raw pairs; 39 blocks; six comparisons.')
