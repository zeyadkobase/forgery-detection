"""Read compressed CASIA and FantasyID archives without extracting paths from them."""
from pathlib import Path
from io import BytesIO
from PIL import Image,ImageOps
import hashlib,tarfile,zipfile,re,random
import numpy as np

def split(key,has_test=False,has_dev=False):
    v=int(hashlib.sha256(str(key).encode()).hexdigest()[:8],16)%100
    if not has_test and v>=80:return 'test'
    if not has_dev and v<15:return 'val'
    return 'train'

def rgb(raw):
    with Image.open(BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert('RGB')

def casia(root,limit=None):
    with zipfile.ZipFile(root/'CASIA2.zip') as z:
        names=[n for n in z.namelist() if Path(n).suffix.lower() in ('.tif','.tiff','.png','.bmp','.jpg','.jpeg') and Path(n).parent.name.lower() in ('au','tp')]
        random.Random(42).shuffle(names)
        counts=[0,0]
        for n in names:
            label=int(Path(n).parent.name.lower()=='tp')
            if limit and counts[label]>=limit:continue
            try: im=rgb(z.read(n))
            except (OSError,ValueError):continue
            counts[label]+=1
            yield split(Path(n).stem),label,im

def fantasy_label(p,official_val):
    parts=[s.lower() for s in p.parts]
    if 'attack' in parts:label=1
    elif set(parts)&{'bonafide','bona_fide','genuine','real','bona-fide'}:label=0
    else:raise ValueError('Unrecognized FantasyID class '+str(p))
    if 'test' in parts:subset='test'
    elif set(parts)&{'dev','val','validation'}:subset='val'
    elif 'train' in parts:
        group=re.split(r'[_-](?:d[123]|[0-9a-f]{8})(?:_|$)',p.stem)[0]
        subset='train' if official_val else split(group,has_test=True)
    else:raise ValueError('Unrecognized FantasyID split '+str(p))
    return subset,label

def fantasy(root):
    with tarfile.open(root/'FantasyID.tgz','r|gz') as tar:
        official_val=any(set(Path(e.name).parts)&{'val','dev','validation'} for e in tar)
    with tarfile.open(root/'FantasyID.tgz','r|gz') as tar:
        for entry in tar:
            p=Path(entry.name)
            if not entry.isfile() or p.suffix.lower() not in ('.jpg','.png','.jpeg') or 'examples' in p.parts:continue
            subset,label=fantasy_label(p,official_val)
            yield subset,label,rgb(tar.extractfile(entry).read())

def documents(root,limit=5000):
    # Ground truth masks define positive and negative REGIONS, never authentic pages.
    import lmdb
    for db in sorted((root/'DocTamper').rglob('data.mdb')):
        env=lmdb.open(str(db.parent),readonly=True,lock=False,readahead=False)
        with env.begin() as tx:
            for i in range(limit):
                data=tx.get(f'image-{i:09d}'.encode())
                if data is None:break
                mask=np.asarray(Image.open(BytesIO(tx.get(f'label-{i:09d}'.encode()))).convert('L'))>0
                im=rgb(data)
                if im.size!=mask.shape[::-1]:raise ValueError('Mask dimensions')
                size=min(256,*im.size)
                rng=random.Random(i)
                y,x=np.where(mask)
                if not len(x):continue
                j=rng.randrange(len(x))
                a=max(0,min(int(x[j])-size//2,im.width-size))
                b=max(0,min(int(y[j])-size//2,im.height-size))
                for _ in range(50):
                    u=rng.randint(0,im.width-size)
                    v=rng.randint(0,im.height-size)
                    if not mask[v:v+size,u:u+size].any() and np.std(im.crop((u,v,u+size,v+size)).convert('L'))>12:
                        subset=split(i,has_test=True) if 'train' in db.parent.name.lower() else 'test'
                        yield subset,1,im.crop((a,b,a+size,b+size))
                        yield subset,0,im.crop((u,v,u+size,v+size))
                        break
        env.close()
