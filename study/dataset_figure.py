"""Render original paired views from the audited FLIR archives."""
import csv
import io
from zipfile import ZipFile
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with open('results/pairs.csv') as source:
    rows = sorted(csv.DictReader(source), key=lambda row: row['timestamp'])
dates = sorted({row['timestamp'][:10] for row in rows})
fig, axes = plt.subplots(3, 2, figsize=(7, 6.8), layout='constrained')
with ZipFile('data/RGB.zip') as rgb, ZipFile('data/IFR.zip') as ir:
    for i, date in enumerate(dates):
        candidates = [row for row in rows if row['timestamp'].startswith(date)]
        row = candidates[len(candidates)//2]
        status = 'FAW-labelled' if row['label'] == '1' else 'Healthy-labelled'
        for ax, archive, field, modality in zip(axes[i], [rgb,ir], ['rgb','thermal'], ['RGB','Thermal JPEG']):
            with Image.open(io.BytesIO(archive.read(row[field]))) as picture:
                ax.imshow(picture.convert('RGB'))
            ax.set_title(f"{modality} | {status} | {row['timestamp'][:10].replace(':','-')}",fontsize=9)
            ax.axis('off')
fig.savefig('figures/flir_pairs.pdf',dpi=230)
