from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import numpy as np, json, hashlib, itertools
d=Path('out')
dest=Path.cwd()
def im(sc,model,order='fixed',i=0):
    h,w=(512,768) if sc=='fixture' else (2622,1206)
    return np.fromfile(d/f'{sc}-{model}-{order}-{i}.rgba',np.uint8).reshape(h,w,4)[:,:,:3]
def info(a,b):
    m=abs(a.astype('i2')-b.astype('i2'));v=m.max(2);e=float((m.astype(np.float64)**2).mean())
    return dict(mae_rgb8=round(float(m.mean()),7), max_rgb8=int(m.max()), pixels_differing=int((v>0).sum()),pixels_over_3=int((v>3).sum()),percent_over_3=round(float(100*(v>3).mean()),7),psnr_db=(round(10*np.log10(255**2/e),4) if e>0 else None))
report={}
for scene in ['real','angle','fixture']:
    byScene={}
    for a,b in [('seven','pre'),('seven','fixed'),('four','live'),('pre','live'),('ewa','live')]:
        byScene[a+'_vs_'+b]=info(im(scene,a),im(scene,b))
    byScene['fixed_repeat_max_rgb8']={m:info(im(scene,m),im(scene,m,'fixed',1))['max_rgb8'] for m in ['four','ewa','seven','pre','live','fixed']}
    byScene['native_gpu_repeats']={m:[info(im(scene,m,'native',0),im(scene,m,'native',i)) for i in [1,2,3]] for m in ['four','seven','pre','ewa']}
    report[scene]=byScene
(dest/'render-baseline-fixed-view.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
P='/System/Library/Fonts/STHeiti Medium.ttc'
def font(sz):return ImageFont.truetype(P,sz)
bg='#f5f5f1'; ink='#15231f'; mute='#4b6259';accent='#1d7054'
W,H=1490,950
sheet=Image.new('RGB',(W,H),bg);p=ImageDraw.Draw(sheet)
def label(x,y,t,size=20,color=ink):p.text((x,y),t,font=font(size),fill=color)
label(30,18,'相同地图和机位，四条显示路径',37)
label(31,66,'同一份导出的 844,334 个高斯，在 Apple M4 上重渲染。使用地图基础色，PLY 没有保存训练的 4×4 纹理。',21,mute)
real=Image.fromarray(im('real','pre'));orig=(1206,2622)
x,y,cw,ch=30,149,264,574
sheet.paste(real.resize((cw,ch),Image.Resampling.LANCZOS),(x,y)); label(x,112,'固定机位 A',24)
boxes=[(968,1502,1193,1712),(711,1644,936,1854),(324,2147,549,2357)]
names=['显示器下沿','桌面细缝','桌板斜边']
for i,(x0,y0,x1,y1) in enumerate(boxes):
    ax,ay=x+x0*cw/orig[0],y+y0*ch/orig[1];bx,by=x+x1*cw/orig[0],y+y1*ch/orig[1]
    p.rectangle((ax,ay,bx,by),outline='#ffe58d',width=2); p.rectangle((ax,ay-16,ax+16,ay),fill='#ffe58d');label(ax+2,ay-16,str(i+1),14)
colX=[320,612,904,1196]; panelW,panelH=266,187
titles=['修前详细 · 插值','v7 参考 · 逐像素','4-ok 参考 · EWA','修后扫描 · EWA']
models=['pre','seven','four','live']
for j,title in enumerate(titles):label(colX[j],111,title,23)
for r,box in enumerate(boxes):
    for j,model in enumerate(models):
        # Same native coordinate crop, shown at equal scale in each column.
        image=Image.fromarray(im('real',model)).crop(box)
        image=image.resize((200,187),Image.Resampling.LANCZOS)
        py=149+r*219
        sheet.paste(image,(colX[j],py))
        label(colX[j],py+190,str(r+1)+'  '+names[r],16,mute)
label(30,751,'固定排序的逐像素结果',25)
label(30,795,'修前详细 / v7 参考',21)
label(315,795,'整图平均绝对差 0.0032 / 255，最大差 4。修后详细与 v7 在此视图逐像素一致。',20,mute)
label(30,833,'修后扫描 / 4-ok 参考',21)
m=report['real']['four_vs_live'];label(315,833,f"整图仅 {m['pixels_differing']} 个像素出现 1 / 255 的差异。旧新 EWA 在此视图得到同样的椭圆外观。",20,mute)
label(30,894,'每列采用相同内部分辨率 844×1835，输出 1206×2622。相同深度键用源高斯编号确定顺序。对照未使用相机图像。',18,mute)
sheet.save(dest/'render-baseline-fixed-view.png',optimize=True)
for sc in report:
    print(sc,{k:(v['mae_rgb8'],v['max_rgb8'],v['pixels_differing']) for k,v in report[sc].items() if '_vs_' in k})
    print(sc,'fixed repeats',report[sc]['fixed_repeat_max_rgb8'])
