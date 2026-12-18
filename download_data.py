import concurrent.futures as cf, time, subprocess, hashlib, zipfile
from pathlib import Path
root=Path("datasets")
root.mkdir(exist_ok=True)
sources=[
("FantasyID.tgz",2554330167,"https://zenodo.org/records/17063366/files/FantasyID.tgz"),
("CASIA2.zip",2745530246,"https://www.kaggle.com/api/v1/datasets/download/divg07/casia-20-image-tampering-detection-dataset")]
def fetch(source):
    name,size,url=source
    dest=root/name
    if dest.exists() and dest.stat().st_size==size:
        print(name,"already present")
    else:
        step=8*1024**2
        def block(start):
            end=min(size,start+step)-1
            path=root/(name+'.'+str(start)+'.part')
            if path.exists() and path.stat().st_size==end-start+1:return path
            for i in range(6):
                p=subprocess.run(['curl','-fsSL','--max-time','75','-r',f'{start}-{end}','-w','%{http_code}','-o',str(path),url],capture_output=True)
                if p.returncode==0 and p.stdout==b'206' and path.stat().st_size==end-start+1:return path
                print(name,start,p.stdout,p.stderr[:90],flush=True)
                time.sleep(5*(1+i))
            raise IOError(start)
        with cf.ThreadPoolExecutor(4) as pool:
            with (root/(name+'.building')).open('wb') as f:
                for i,path in enumerate(pool.map(block,range(0,size,step))):
                    f.write(path.read_bytes())
                    if i%10==0: print(name,f.tell(),size,flush=True)
        (root/(name+'.building')).replace(dest)
    if name.endswith('tgz'):
        with dest.open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest()!='5a6e608762f640db026ac122b4400a72':raise ValueError('FantasyID checksum')
    else:
        with zipfile.ZipFile(dest) as z:
            if z.testzip() is not None:raise ValueError('CASIA checksum')
    print(name,'verified',flush=True)
    for path in root.glob(name+'.*.part'):
        if path.name.split('.')[-2].isdigit():path.unlink()
if __name__=='__main__':
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(fetch,sources))
