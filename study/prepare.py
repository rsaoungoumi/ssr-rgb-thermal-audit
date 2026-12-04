import argparse, hashlib, io, json, re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlretrieve
from PIL import Image
import numpy as np

FILES = {'RGB': (52260374,'5607294e7ad80d59342f7a53cbcd2b8a'), 'IFR': (52260368,'0549669806ef9d84a835c101565076cf')}

def prepare(data, out, download=False):
    records = {}
    for modality, (file_id, checksum) in FILES.items():
        path = data / f'{modality}.zip'
        if not path.exists() and download:
            data.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.part')
            urlretrieve(f'https://ndownloader.figshare.com/files/{file_id}',tmp)
            tmp.replace(path)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest() != checksum:
                raise ValueError(f'Archive checksum mismatch: {path}')
        entries = []
        with ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                match = re.fullmatch(rf'{modality}/(Healthy|FAW) \(FLIR\)/[^/]+\.(jpg|jpeg)',name,re.I)
                if not match:
                    continue
                raw = archive.read(name)
                with Image.open(io.BytesIO(raw)) as image:
                    exif=image.getexif()
                    ext=exif.get_ifd(34665)
                    entries.append(dict(name=name,y=int(match[1].upper()=='FAW'),
                        time=ext.get(36867) or exif.get(306), uid=ext.get(42016),
                        sha256=hashlib.sha256(raw).hexdigest(),
                        image=np.asarray(image.convert('RGB' if modality=='RGB' else 'L').resize((96,96),Image.Resampling.BILINEAR)).copy()))
        records[modality]=entries
    out.mkdir(parents=True,exist_ok=True)
    summary={}
    for key in ('uid','time'):
        r,t=({x[key] for x in records[m] if x[key]} for m in FILES)
        summary[key]={'shared':len(r&t),'rgb_unique':len(r),'ifr_unique':len(t)}
    print(summary)
    for m, rows in records.items():
        print(m,Counter((x['time'][:10] if x['time'] else 'unknown',x['y']) for x in rows))
        np.savez_compressed(out/f'{m}.npz', images=np.stack([x.pop('image') for x in rows]))
        (out/f'{m}.json').write_text(json.dumps(rows,indent=2))
    (out/'metadata_overlap.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--out',type=Path,default=Path('prepared'))
    p.add_argument('--download',action='store_true')
    a=p.parse_args()
    prepare(a.data,a.out,a.download)
