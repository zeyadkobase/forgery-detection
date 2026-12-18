import cv2 as cv
import numpy as np
from PIL import Image
from pathlib import Path
cv.setNumThreads(1)

def features(im):
    a=np.asarray(im)
    if max(im.size)>1400:
        scale=1400/max(im.size)
        a=cv.resize(a,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    gray=cv.cvtColor(a,cv.COLOR_RGB2GRAY)
    fields=[]
    for q in (75,90,96):
        jpeg=cv.imencode('.jpg',a,[cv.IMWRITE_JPEG_QUALITY,q])[1]
        r=cv.absdiff(a,cv.imdecode(jpeg,cv.IMREAD_COLOR))
        fields.append(cv.cvtColor(r,cv.COLOR_RGB2GRAY))
    fields.extend([cv.absdiff(gray,cv.medianBlur(gray,3)),cv.convertScaleAbs(cv.Laplacian(gray,cv.CV_16S)),cv.absdiff(gray,cv.GaussianBlur(gray,(5,5),1.2))])
    out=[]
    for f in fields:
        for grid in [8,24]:
            tiles=cv.resize(f.astype('f'),(grid,grid),interpolation=cv.INTER_AREA)
            out.extend(np.percentile(tiles,[5,25,50,75,90,95,99,100]))
            out.extend([tiles.std(),tiles.mean(),np.abs(tiles-cv.blur(tiles,(3,3))).max()])
        out.extend((np.bincount(f.ravel(),minlength=256)[:16]/f.size))
    for axis in (0,1):
        dif=np.abs(np.diff(gray.astype('f'),axis=axis)).mean(axis=1-axis)
        phase=np.array([dif[i::8].mean() for i in range(8)])
        out.extend([phase.std(),phase[-1],phase.mean(),phase.max(),phase.min()])
    return np.array(out,dtype='f')

def votes(model,im):
    v=model.getVotes(features(im)[None],0)[1]
    return float(v[1]/v.sum())

def compare(im,ref):
    def resize(x):
        x=x.copy()
        x.thumbnail((1500,1500))
        return np.asarray(x)
    dst,src=resize(im),resize(ref)
    h,w=dst.shape[:2]
    gray=lambda x:cv.cvtColor(x,cv.COLOR_RGB2GRAY)
    d,s=gray(dst),gray(src)
    if np.array_equal(src,dst):
        aligned=src
        valid=np.ones_like(d)
    else:
        detector=cv.SIFT_create(nfeatures=3500)
        ka,fa=detector.detectAndCompute(s,None)
        kb,fb=detector.detectAndCompute(d,None)
        if fa is None or fb is None or len(fb)<2:raise ValueError('Too little detail to align the two copies.')
        matches=[a for a,b in cv.BFMatcher().knnMatch(fa,fb,k=2) if a.distance<.72*b.distance]
        if len(matches)<15:raise ValueError('Use a trusted copy of this same page or card.')
        pts=lambda kp,idx:np.float32([kp[i].pt for i in idx])
        x=pts(ka,[m.queryIdx for m in matches])
        y=pts(kb,[m.trainIdx for m in matches])
        mat,ok=cv.findHomography(x,y,cv.RANSAC,3)
        if mat is None or ok.sum()<12 or ok.mean()<.45 or cv.contourArea(cv.convexHull(y[ok.ravel()>0]))<w*h*.08:
            raise ValueError('Alignment uncertain. Use a clearer copy of the same document.')
        aligned=cv.warpPerspective(src,mat,(w,h))
        valid=cv.warpPerspective(np.ones_like(s),mat,(w,h))
        if valid.mean()<.75:raise ValueError('Too little overlap between copies.')
    delta=cv.absdiff(cv.GaussianBlur(gray(aligned),(5,5),1),cv.GaussianBlur(d,(5,5),1)).astype('f')
    delta=np.abs(delta-np.median(delta[valid>0]))
    mask=((delta>40)&(valid>0)).astype('uint8')
    if mask.mean()>.17:raise ValueError('Differences too widespread. Check lighting, page and alignment.')
    regions=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,9),np.uint8))
    boxes=[]
    view=dst.copy()
    for x,y,bw,bh,_ in cv.connectedComponentsWithStats(regions)[2][1:]:
        if mask[y:y+bh,x:x+bw].sum()<max(10,w*h*.00002):continue
        cv.rectangle(view,(x,y),(x+bw,y+bh),(240,45,35),2)
        boxes.append([int(x),int(y),int(bw),int(bh)])
    return Image.fromarray(view),boxes
