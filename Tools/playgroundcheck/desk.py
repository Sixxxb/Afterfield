"""Render an occlusion control on the measured TUM sample using real Metal.

First run Tools/rgbdseedcheck/run.py. Then use its TUM 'fixed' map and the original registered depth PNG:
python3 Tools/playgroundcheck/desk.py --map /tmp/seed-check/tum/fixed --depth /data/TUM/TUM_depth.png --output /tmp/play-desk

Requires the same dependencies as rgbdseedcheck on an Apple GPU. The fitted tabletop only sets world up
and initial drop locations. Ground support, car orientation and occlusion all use the Gaussian map.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--map", type=Path, required=True, dest="prefix")
parser.add_argument("--depth", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
here = Path(__file__).resolve().parent
app = here.parents[1]/"SplatSLAM"
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
(output/"native").mkdir(exist_ok=True)


def run(*command):
    subprocess.run([str(v) for v in command],cwd=output,check=True)


depth = np.asarray(Image.open(args.depth),dtype=float)/5000
y,x = np.indices(depth.shape)
rays = np.stack([(x-319.5)/525,(y-239.5)/525,np.ones(depth.shape)],axis=-1)
mask = (x>174)&(x<233)&(y>217)&(y<242)&(depth>0)
for _ in range(5):
    n = np.linalg.lstsq(rays[mask], 1/depth[mask],rcond=None)[0]
    mask &= abs(1/(rays@n)-depth)<0.045
up = n/np.linalg.norm(n)
if up[1]>0:
    up = -up
right = np.array([1,0,0])-up*up[0]
right /= np.linalg.norm(right)
basis = np.stack([right,up,np.cross(right,up)],axis=1)


def tabletop(u,v):
    return rays[v,u]/(n@rays[v,u])


anchor = tabletop(320,225)
pose = np.eye(4)
pose[:3,:3],pose[:3,3] = basis.T,-basis.T@anchor
pose.astype("f4").tofile(output/"desk.pose")
g = np.fromfile(args.prefix.with_suffix(".bin"),"f4").reshape(-1,16)
g[:,:3] = (g[:,:3]-anchor)@basis
rotation = Rotation.from_matrix(basis.T)*Rotation.from_quat(g[:,8:12][:,[1,2,3,0]])
g[:,8:12] = rotation.as_quat()[:,[3,0,1,2]]
g.tofile(output/"desk.bin")
shutil.copyfile(args.prefix.with_suffix(".tex"),output/"desk.tex")
for spot,u,v in [("clear",210,229),("behind",166,226)]:
    (output/(spot+".spot")).write_text(" ".join(map(str,basis.T@(tabletop(u,v)-anchor))))

# The existing archived-map renderer is an executable, not a library. Insert the diagnostic
# callbacks in its temporary copy; all projection, sorting and color rendering remain identical.
main = (here.parent/"fixedview/render.swift").read_text()
hooks = {
    "  let renderCB = q.makeCommandBuffer()!": """  let desk = try DeskOverlay(device: d, queue: q, world: world, count: n,
        splats: allS, order: value, visible: counter, args: draw, camera: cam, ewa: isEWA)
  let renderCB = q.makeCommandBuffer()!""",
    "  re.endEncoding()":"  re.endEncoding()\n  desk.draw(renderCB, target: picture, camera: cam)",
}
for original,instrumented in hooks.items():
    if main.count(original)!=1:
        raise RuntimeError("RGB-D diagnostic renderer changed; verify hook for "+original)
    main = main.replace(original,instrumented)
(output/"main.swift").write_text(main)
for name in ["Playground","Display","RadixSort"]:
    run("xcrun","-sdk","macosx","metal","-std=metal3.0","-c",app/"Shaders"/(name+".metal"),"-o",name+".air")
run("xcrun","-sdk","macosx","metallib","Display.air","RadixSort.air","-o","native/current.metallib")
run("xcrun","-sdk","macosx","metallib","Playground.air","-o","play.metallib")
engine = [app/"Engine"/(name+".swift") for name in ("PlaygroundCarController","PlaygroundCarMesh","PlaygroundDriveGPU","PlaygroundGPU")]
run("xcrun","swiftc","-O","-import-objc-header",app/"SplatSLAM-Bridging-Header.h",*engine,here/"DeskOverlay.swift","main.swift","-o","render")
images = {}
for spot in ("clear","behind"):
    for mode in ("occlusion","no-occlusion","empty"):
        run(output/"render","current","rgbd","1","native","desk","desk.pose",spot,mode)
        raw = np.fromfile(output/"desk.render","f2").astype("f4").reshape(480,640,4)
        images[spot,mode] = np.clip(raw[:,:,:3]+(1-raw[:,:,3:])*.14,0,1)

counts = {}
for spot,roi in [("behind",np.s_[196:241,145:188]),("clear",np.s_[203:243,180:235])]:
    with_z,no_z,empty = [images[spot,m][roi] for m in ("occlusion","no-occlusion","empty")]
    mask = np.max(abs(no_z-empty),axis=-1)>.05
    hidden = mask & (np.max(abs(with_z-empty),axis=-1)<.01)
    counts[spot] = {"detectable_car_pixels":int(mask.sum()),"hidden_by_scene_depth":int(hidden.sum())}
(output/"playground-desk.json").write_text(json.dumps({"pixels":counts,"map_centers":len(g),
    "source":"Open3D SampleTUMRGBDImage, single Kinect capture and a frozen seeded map.",
    "pixel_rule":"In each fixed ROI, maximum channel difference from no-car image >.05 without depth and <.01 with depth. The published frame is same-view, with metric up aligned to the tabletop. Depth intervals between the die and the hidden car are unobserved.",
    "reproduce":__doc__.splitlines()[3]},indent=2)+"\n")
crop=np.s_[189:252,111:230]
fig,axes=plt.subplots(1,4,figsize=(12.6,3.0),width_ratios=[1.2,1,1,1],layout="constrained")
clear=images["clear","occlusion"]
axes[0].imshow(clear)
axes[0].add_patch(Rectangle((111,189),119,63,fill=False,edgecolor="#a3ed38",lw=1))
axes[0].set_title("Frozen Gaussian map")
for ax,img,title in zip(axes[1:],[clear,images["behind","no-occlusion"],images["behind","occlusion"]],
                        ["Open tabletop","Behind die · no occlusion","Behind die · median depth"]):
    ax.imshow(img[crop],interpolation="nearest")
    ax.set_title(title)
for ax in axes:
    ax.axis("off")
fig.suptitle("TUM measured desk · same map and camera · 12 cm vehicle · Metal",fontsize=13)
fig.savefig(output/"playground-desk.png",dpi=145)
print(counts)
