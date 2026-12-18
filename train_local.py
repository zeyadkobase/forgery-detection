import sys,json,time
sys.path.insert(0,'.deps')
from sources import *
from screening import *
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from collections import deque

root=Path('datasets')
def train(key,items):
    x=[]; y=[]; subsets=[]
    pending=deque()
    def collect():
        subset,label,f=pending.popleft()
        x.append(f.result())
        y.append(label)
        subsets.append(subset)
        if len(x)%500==0:print(key,len(x),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for subset,label,im in items:
            pending.append((subset,label,pool.submit(features,im)))
            if len(pending)>10:collect()
        while pending:collect()
    x=np.stack(x)
    y=np.array(y,dtype='i')
    subsets=np.array(subsets)
    np.savez(root/(key+'.npz'),x=x,y=y,subsets=subsets)
    fit(key,x,y,subsets)

def fit(key,x,y,subsets):
    rng=np.random.default_rng(42)
    cv.setRNGSeed(42)
    print(key,Counter(zip(subsets.tolist(),y.tolist())),flush=True)
    groups=[np.flatnonzero((subsets=='train')&(y==i)) for i in (0,1)]
    n=min(map(len,groups))
    if n<30:raise ValueError('Insufficient training images')
    ids=np.concatenate([rng.choice(g,n,replace=False) for g in groups])
    forest=cv.ml.RTrees_create()
    forest.setMaxDepth(16)
    forest.setMinSampleCount(3)
    forest.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER,160,0))
    forest.train(x[ids],cv.ml.ROW_SAMPLE,y[ids])
    report={'training_per_class':n}
    for subset in ('val','test'):
        keep=subsets==subset
        if not keep.any():continue
        v=forest.getVotes(x[keep],0)[1:]
        scores=v[:,1]/v.sum(1)
        truth=y[keep]
        def stats(t):
            pred=scores>=t
            tn,fp,fn,tp=map(int,np.bincount(2*truth+pred,minlength=4))
            return dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(truth),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),balanced_accuracy=(tn/max(1,tn+fp)+tp/max(1,tp+fn))/2)
        if subset=='val':
            report['threshold']=float(max(np.arange(.2,.81,.01),key=lambda t:stats(t)['balanced_accuracy']))
        result=stats(report.get('threshold',.5))
        pos,neg=scores[truth==1],scores[truth==0]
        if len(pos)*len(neg):
            result['auc']=float(np.mean([(s>neg).mean()+.5*(s==neg).mean() for s in pos]))
        report[subset]=result
    print(report,flush=True)
    Path(key+'.json').write_text(json.dumps(report,indent=2))
    forest.save(key+'.tmp.xml')
    Path(key+'.tmp.xml').replace(key+'.xml')

if __name__=='__main__':
    for key in sys.argv[1:] or ['casia','fantasy','documents']:
        if key=='documents' and not list((root/'DocTamper').rglob('data.mdb')):
            print('DocTamper unavailable')
            continue
        if key not in ('casia','fantasy','documents'):raise ValueError(key)
        train(key,globals()[key](root))
