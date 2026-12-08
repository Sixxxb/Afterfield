from pathlib import Path
import numpy as np

d=Path.cwd()
w,h,F=768,512,700.
rows=[];tex=[]
def splat(px,py,z,sx,sy,tiny,tilt,roll,base,texStrength=.32,phase=0,alpha=.86):
    a,b=np.deg2rad([roll,tilt])*0.5
    q=np.array([-np.sin(a)*np.sin(b),np.cos(a)*np.sin(b),np.sin(a)*np.cos(b),np.cos(a)*np.cos(b)])
    r=np.zeros(16,np.float32)
    r[:4]=[(px+.5-w/2)*z/F,(py+.5-h/2)*z/F,z,np.log(alpha/(1-alpha))]
    r[4:7]=np.log(np.asarray([sx,sy,tiny])*z/F);r[8:12]=q[[3,0,1,2]];r[12:15]=base
    rows.append(r)
    t=np.zeros((4,4,3),np.float32)
    for y in range(4):
        for x in range(4):
            t[y,x]=texStrength*np.array([(-1)**(x+y+phase), (x-1.5)/1.5, (y-1.5)/1.5])
    tex.append(t)
# Six regions: four bivariate geometry/texture cases plus two controls.
for idx,(ox,oy) in enumerate([(0,0),(256,0),(512,0),(0,256),(256,256),(512,256)]):
    for j in range(5,245,16):
        for i in range(5,245,16):
            z=2.15+0.001*i/16
            splat(ox+i,oy+j,z,11,11,.15,0,0,(.17,.22,.27),.025,alpha=.88)
    if idx==0: # tilted, textured, crossed slivers
        for i in range(9): 
            splat(ox+50+i*17,oy+115+i%3*16,2.10-i*.004,41,25,.25,84,(-1)**i*28,(.58,.48,.35),phase=i)
    elif idx==1: # overlapping, deliberately same 16-bit center-depth bin across multiple SIMD groups
        for i in range(160):
            x=ox+110+29*np.cos(i*1.63);y=oy+124+25*np.sin(i*1.1)
            splat(x,y,2.067+i%2*.00001,25,18,.1,i%72,i*19%180,(.75,.23,.42) if i%2 else (.16,.68,.7),phase=i,alpha=.45)
    elif idx==2: # one-pixel and subpixel strokes
        for i in range(18):
            splat(ox+31+i*11,oy+135,1.98,27,.12+.07*(i%4),.07,12,30+i%3*15,(.84,.61,.32),.22,phase=i)
    elif idx==3: # mildly oblique surfaces for reference
        for i in range(25):
            splat(ox+50+40*(i%5),oy+40+40*(i//5),1.9+.001*i,20,15,.2,32,i*19,(.47,.56,.6),phase=i)
    elif idx==4: # near-grazing, high aspect ratio
        for i in range(49):
            splat(ox+40+28*(i%7),oy+40+28*(i//7),2+.00045*i,47,9,.1,89.8,30+i%5*17,(.64,.52,.29),phase=i)
    else: # almost head-on regular texture quads
        for i in range(20):
            splat(ox+55+35*(i%5),oy+50+45*(i//5),1.85+.01*i,20,15,.1,0,0,(.55,.46,.58),phase=i)
np.array(rows,dtype='f4').tofile(d/'fixture.bin')
np.array(tex,dtype='f4').tofile(d/'fixture.texture.bin')
print(len(rows),'fixture points')
