import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont
from io import BytesIO

def jpeg(im,q):
    b=BytesIO()
    im.save(b,'JPEG',quality=q)
    return b.getvalue()

def ela(im):
    diff=ImageChops.difference(im,Image.open(BytesIO(jpeg(im,90))))
    scale=255/max(1,max(v for _,v in diff.getextrema()))
    return diff.point(lambda x:x*scale).resize((224,224))

def patches(e):
    x=np.asarray(e,dtype='f').mean(2)/12
    return x.reshape(28,8,28,8).transpose(0,2,1,3).reshape(784,64)

class Net:
    def __init__(self):
        with np.load('demo.npz') as f:
            self.w,self.b,self.v,self.c=[f[k] for k in 'wbvc']

    def predict(self,im):
        e=ela(im)
        a=np.maximum(0,patches(e)@self.w+self.b)
        logit=a.mean(0)@self.v+self.c
        # GAP + linear head gives the exact spatially averaged logit gradient.
        cam=np.maximum(0,a@(self.v/784)).reshape(28,28)
        return float(1/(1+np.exp(-np.clip(logit,-60,60)))),e,cam

def pair(r):
    width=int(r.choice([448,672,896]))
    im=Image.new('RGB',(width,int(width*r.uniform(.8,1.5))),('white'))
    d=ImageDraw.Draw(im)
    size=int(width*r.uniform(.024,.045))
    font=ImageFont.truetype('arial.ttf',size)
    ink=r.choice(['#243456','#151515','#414141']).item()
    d.text((20,12),'SAMPLE   /   ORDER SUMMARY',fill=ink,font=font)
    rows=list(range(size*3,im.height-size*2,2*size))
    for i,y in enumerate(rows):
        d.line((20,y-4,width-20,y-4),fill='#aaaaaa')
        d.text((20,y),f'Item {i+1:02}     Ref. {r.integers(10000,99999)}',font=font,fill=ink)
        d.text((int(width*.7),y),f'{r.integers(100,900)}.00',font=font,fill=ink)
    clean=Image.open(BytesIO(jpeg(im,int(r.choice([85,88,90,90,90,92]))))).convert('RGB')
    edit=clean.copy()
    d=ImageDraw.Draw(edit)
    for y in r.choice(rows,size=max(1,len(rows)//2),replace=False):
        d.rectangle((int(width*.68),int(y),width-20,int(y)+size+2),fill='white')
        d.text((int(width*.7),int(y)),f'{r.integers(100,900)}.00',font=font,fill='#102488')
    return clean,edit

if __name__=='__main__':
    r=np.random.default_rng(41)
    x=np.stack([patches(ela(im)) for i in range(180) for im in pair(r)])
    y=np.arange(len(x))%2
    params=[r.normal(0,.16,(64,48)).astype('f'),np.zeros(48,'f'),r.normal(0,.2,48).astype('f'),np.zeros((),'f')]
    w,b,v,c=params
    m=[0]*4
    s=[0]*4
    t=0
    for epoch in range(50):
        for ix in (r.permutation(len(x)//2)[:,None]*2+np.arange(2)).reshape(-1,12):
            u=x[ix]
            a=np.maximum(0,u@w+b)
            h=a.mean(1)
            dz=(1/(1+np.exp(-np.clip(h@v+c,-50,50)))-y[ix]).astype('f')/len(ix)
            da=((a>0)*(dz[:,None,None]*v/784)).reshape(-1,48)
            t+=1
            for j,g in enumerate([u.reshape(-1,64).T@da,da.sum(0),h.T@dz,dz.sum()]):
                m[j]=.9*m[j]+.1*g
                s[j]=.999*s[j]+.001*g*g
                params[j]-=.012*m[j]/(1-.9**t)/(np.sqrt(s[j]/(1-.999**t))+1e-7)
    np.savez('demo.npz',w=w,b=b,v=v,c=c)
    net=Net()
    for i in range(10):
        ims=pair(r)
        print([round(net.predict(im)[0],3) for im in ims])
        if i==0:
            for im,name in zip(ims,['original','edited']):
                im.save(name+'.png')

