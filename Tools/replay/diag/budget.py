import json, os, sys
import numpy as np
dump, root = sys.argv[1], sys.argv[2]
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'analyze_views.py')).read().split('rows = []')[0].replace('dump, root = sys.argv[1], sys.argv[2]',''))
def fshift(img, sx, sy):
    H,W=img.shape[:2]; ky=np.fft.fftfreq(H)[:,None]; kx=np.fft.fftfreq(W)[None,:]
    ph=np.exp(-2j*np.pi*(kx*sx+ky*sy))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[...,c])*ph)) for c in range(3)],-1)
def psnr(a,b,m): return -10*np.log10(((a-b)[m]**2).mean())
res={'held':[], 'train':[]}
for v in views:
    W,H=v["width"],v["height"]
    r=np.fromfile(os.path.join(dump,f"kf{v['id']}_render.f32"),dtype=np.float32).reshape(H,W,3).astype(np.float64)
    t=np.fromfile(os.path.join(dump,f"kf{v['id']}_target.u8"),dtype=np.uint8).reshape(H,W,4)[...,:3]/255.0
    L=lambda a:0.299*a[...,0]+0.587*a[...,1]+0.114*a[...,2]
    sx,sy,_=shift(L(r),L(t))
    m=np.zeros((H,W),bool); b=8; m[b:-b,b:-b]=True
    p0=psnr(r,t,m)
    rs=fshift(r,-sx,-sy); p1=psnr(rs,t,m)
    # per-channel affine (gain+offset) colour fix on shifted
    rc=rs.copy()
    for c in range(3):
        A=np.vstack([rs[...,c][m],np.ones(m.sum())]).T; g=np.linalg.lstsq(A,t[...,c][m],rcond=None)[0]; rc[...,c]=rs[...,c]*g[0]+g[1]
    p2=psnr(rc,t,m)
    res[v['set'] if v['set']=='train' else 'held'].append((v['id'],p0,p1,p2))
for k,a in res.items():
    a=np.array(a); print(k, len(a), "raw %.2f  +shift %.2f  +shift+colour %.2f (mean PSNR)"%tuple(a[:,1:].mean(0)))
    if k=='held':
        for row in a: print("  kf%2d  %.2f -> %.2f -> %.2f"%tuple(row))
