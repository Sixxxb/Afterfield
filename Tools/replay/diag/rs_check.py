import json, math, os, sys
import numpy as np
sys.argv=[sys.argv[0]]+sys.argv[1:]
dump, root = sys.argv[1], sys.argv[2]
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'analyze_views.py')).read().split('rows = []')[0].replace('dump, root = sys.argv[1], sys.argv[2]',''))
out=[]
for v in views:
    W,H=v["width"],v["height"]
    r=np.fromfile(os.path.join(dump,f"kf{v['id']}_render.f32"),dtype=np.float32).reshape(H,W,3)
    t=np.fromfile(os.path.join(dump,f"kf{v['id']}_target.u8"),dtype=np.uint8).reshape(H,W,4)[...,:3]/255.0
    L=lambda a:0.299*a[...,0]+0.587*a[...,1]+0.114*a[...,2]
    gr,gt=L(r),L(t); h=H//2
    tx,ty,_=shift(gr[:h],gt[:h]); bx,by,_=shift(gr[h:],gt[h:])
    k=ids_sorted.index(v["id"]); a,b=max(0,k-1),min(len(ids_sorted)-1,k+1)
    fa,fb=byid[ids_sorted[a]],byid[ids_sorted[b]]
    Ta=np.array(fa["transform"]).reshape(4,4);Tb=np.array(fb["transform"]).reshape(4,4)
    dt=max(1e-3,fb["timestamp"]-fa["timestamp"])
    R=Ta[:3,:3].T@Tb[:3,:3]
    w=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/2/dt  # ARKit cam frame rad/s (x right,y up,z back)
    out.append((v["id"],bx-tx,by-ty,w[1],w[0],v["psnr"]))
o=np.array(out)
fx=byid[ids_sorted[0]]["intrinsics"][0]*o[0,0]*0+1
print("corr(dx_bottom-top, yaw rate)", np.corrcoef(o[:,1],o[:,3])[0,1].round(2), " corr(dy_b-t, pitch rate)", np.corrcoef(o[:,2],o[:,4])[0,1].round(2))
print("median |dx b-t| px", np.median(np.abs(o[:,1])).round(2), "p90", np.percentile(np.abs(o[:,1]),90).round(2))
print("median |yaw| deg/s", np.degrees(np.median(np.abs(o[:,3]))).round(1))
# slope px per rad/s
A=np.vstack([o[:,3],np.ones(len(o))]).T; s=np.linalg.lstsq(A,o[:,1],rcond=None)[0]; print("fit dx = %.2f * yaw(rad/s) + %.2f"%tuple(s))
