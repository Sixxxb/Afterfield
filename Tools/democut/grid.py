"""2x2 static split grid (camera left of the divider, 3DGS right) + per-view image pairs for docs/compare.
Usage: python3 Tools/democut/grid.py docs/compare dump eval.txt  (run from the repo root; pick views in V)."""
import re, sys
from PIL import Image, ImageDraw, ImageFont
ps={}
for l in open(sys.argv[3] if len(sys.argv)>3 else 'eval.txt'):
    m=re.search(r"train mapped\s+frame\s+(\d+).*@960 PSNR ([\d.]+)",l)
    if m: ps[int(m.group(1))]=float(m.group(2))
DUMP=sys.argv[2] if len(sys.argv)>2 else 'dump'
V=[(47,'Desk',.5),(40,'Upper shelf',.5),(3,'Left shelf',.5),(24,'Wardrobe',.44)]
B='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
out=sys.argv[1] if len(sys.argv)>1 else 'docs/compare'
TW,TH,G=540,720,12
grid=Image.new('RGB',(2*TW+3*G,2*TH+3*G),(13,17,23))
for i,(k,name,sp) in enumerate(V):
    im=Image.open(f'{DUMP}/mapped_kf{k}.ppm').convert('RGB'); w,h=im.size; h//=2
    ren=im.crop((0,0,w,h)).rotate(-90,expand=True); gt=im.crop((0,h,w,2*h)).rotate(-90,expand=True)
    gt.save(f'{out}/kf{k:02d}-camera.jpg',quality=88); ren.save(f'{out}/kf{k:02d}-3dgs.jpg',quality=88)
    g=gt.resize((TW,TH),Image.LANCZOS); r=ren.resize((TW,TH),Image.LANCZOS)
    cx=int(TW*sp); t=r.copy(); t.paste(g.crop((0,0,cx,TH)),(0,0))
    d=ImageDraw.Draw(t,'RGBA')
    d.rectangle((cx-1,0,cx+1,TH),fill=(255,255,255))
    d.ellipse((cx-17,TH//2-17,cx+17,TH//2+17),fill=(255,255,255))
    d.polygon([(cx-11,TH//2),(cx-4,TH//2-6),(cx-4,TH//2+6)],fill=(20,20,20)); d.polygon([(cx+11,TH//2),(cx+4,TH//2-6),(cx+4,TH//2+6)],fill=(20,20,20))
    F1=ImageFont.truetype(B,20); F2=ImageFont.truetype(B,22)
    def tag(xy,text,anchor,f,fill=(255,255,255)):
        bb=d.textbbox(xy,text,font=f,anchor=anchor); d.rounded_rectangle((bb[0]-9,bb[1]-6,bb[2]+9,bb[3]+6),8,fill=(0,0,0,165)); d.text(xy,text,font=f,fill=fill,anchor=anchor)
    tag((16,18),'iPhone camera','la',F1); tag((TW-16,18),'Afterfield 3DGS','ra',F1)
    tag((TW//2,TH-20),f'{name} · PSNR {ps[k]:.1f} dB','md',F2,(220,220,220))
    grid.paste(t,(G+(i%2)*(TW+G),G+(i//2)*(TH+G)))
grid.save('media/camera-vs-3dgs-grid.jpg',quality=86)
print({k:ps[k] for k,_,_ in V})
