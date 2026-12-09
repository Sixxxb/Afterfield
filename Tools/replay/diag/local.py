import json, os, sys
import numpy as np
dump, root = sys.argv[1], sys.argv[2]
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'analyze_views.py')).read().split('rows = []')[0].replace('dump, root = sys.argv[1], sys.argv[2]',''))
allm=[];held=[]
for v in views:
    W,H=v["width"],v["height"]
    r=np.fromfile(os.path.join(dump,f"kf{v['id']}_render.f32"),dtype=np.float32).reshape(H,W,3)
    t=np.fromfile(os.path.join(dump,f"kf{v['id']}_target.u8"),dtype=np.uint8).reshape(H,W,4)[...,:3]/255.0
    L=lambda a:0.299*a[...,0]+0.587*a[...,1]+0.114*a[...,2]
    gr,gt=L(r),L(t); T=64; mags=[]
    for y in range(0,H-T+1,T//2):
        for x in range(0,W-T+1,T//2):
            a,b=gr[y:y+T,x:x+T],gt[y:y+T,x:x+T]
            if b.std()<0.03: continue
            sx,sy,pk=shift(a*np.hanning(T)[:,None]*np.hanning(T)[None],b*np.hanning(T)[:,None]*np.hanning(T)[None])
            if pk<0.15: continue
            mags.append(np.hypot(sx,sy))
    if mags:
        s=(v['id'],v['set'],np.median(mags),np.percentile(mags,90),len(mags)); allm.append(s)
for s in allm:
    if s[1]!='train': print("held kf%2d local |shift| median %.2f p90 %.2f (%d tiles)"%(s[0],s[2],s[3],s[4]))
tr=np.array([s[2] for s in allm if s[1]=='train']); t9=np.array([s[3] for s in allm if s[1]=='train'])
print("train views: median of local |shift| %.2f, p90 %.2f px (384 px wide)"%(np.median(tr),np.median(t9)))
