import server
from screening import *
from sources import documents
import sys,tempfile,tarfile
sys.path.insert(0,'.reader')
import lmdb
from io import BytesIO
original=Image.open('original.png')
edit=Image.open('edited.png')
assert not compare(original,original)[1]
assert len(compare(edit,original)[1])==6
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    folder=root/'DocTamper'/'DocTamperV1-Train'
    folder.mkdir(parents=True)
    env=lmdb.open(str(folder))
    mask=Image.new('L',original.size)
    mask.paste(255,(313,73,337,83))
    f=BytesIO()
    mask.save(f,'PNG')
    with env.begin(write=True) as tx:
        tx.put(b'image-000000000',Path('edited.png').read_bytes())
        tx.put(b'label-000000000',f.getvalue())
    env.close()
    pairs=list(documents(root))
    assert len(pairs)==2 and pairs[0][0]==pairs[1][0] and [a[1] for a in pairs]==[1,0]
    print('DocTamper mock LMDB passed')
archive=Path('datasets/FantasyID.tgz')
if archive.stat().st_size<2554330167:archive=archive.with_suffix('.tgz.building')
with tarfile.open(archive,'r|gz') as t:
    cards={}
    for entry in t:
        if entry.name.startswith('FantasyID/test/'):break
        if 'portugal-' in entry.name or 'usa-' in entry.name:
            cards[Path(entry.name).stem]=Image.open(BytesIO(t.extractfile(entry).read())).convert('RGB')
for name,im in cards.items():
    if '-d' in name:
        ref=cards[name.split('-d')[0]]
        print(name,im.size,len(compare(im,ref)[1]),'changed regions')
        assert compare(im,ref)[1]
        assert not compare(ref,ref)[1]
