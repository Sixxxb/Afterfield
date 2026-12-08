"""Run on macOS with Xcode, NumPy, Pillow, SciPy and Matplotlib.

Pass extracted directories from open3d.data.SampleRedwoodRGBDImages and
open3d.data.SampleTUMRGBDImage. From Python with open3d installed, each fixture's
extract_dir supplies that directory. Example with the version directories adjacent:

python3 Tools/rgbdseedcheck/run.py --redwood /data/Redwood --tum /data/TUM --output /tmp/seed-check
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, minimum_filter

here = Path(__file__).resolve().parent
project = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--redwood", required=True, type=Path)
parser.add_argument("--tum", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--v7", type=Path, default=project.parent / "SplatSLAM_v7.0")
parser.add_argument("--v4", type=Path, default=project.parent / "SplatSLAM 4-ok-version")
args = parser.parse_args()
work = args.output.resolve()
work.mkdir(exist_ok=True, parents=True)
(work / "native").mkdir(exist_ok=True)
shaders = project / "SplatSLAM/Shaders"


def run(*cmd):
    subprocess.run([str(arg) for arg in cmd], cwd=work, check=True)


def metal_library(folder, sources, target):
    objects = []
    for source in sources:
        obj = work / (target.stem + "-" + source + ".air")
        run("xcrun", "-sdk", "macosx", "metal", "-std=metal3.0", "-I", folder,
            "-c", folder / (source + ".metal"), "-o", obj)
        objects.append(obj)
    run("xcrun", "-sdk", "macosx", "metallib", *objects, "-o", target)


run("xcrun", "-sdk", "macosx", "clang++", "-fobjc-arc", "-std=c++17", "-O2", "-I", shaders,
    "-framework", "Metal", "-framework", "Foundation", here / "seed.mm", "-o", work / "seed")
run("xcrun", "swiftc", "-O", "-import-objc-header", project / "SplatSLAM/SplatSLAM-Bridging-Header.h",
    here.parent / "fixedview/render.swift", "-o", work / "render")
for name, src in (("four", args.v4.resolve() / "SplatSLAM/Shaders"),
                  ("seven", args.v7.resolve() / "SplatSLAM/Shaders"), ("current", shaders)):
    metal_library(src, ["MapOps"], work / (name + ".metallib"))
    if name != "seven":
        metal_library(src, ["Display", "RadixSort"], work / "native" / (name + ".metallib"))

# Both camera matrices use OpenCV right/down/forward. The held-out Redwood camera never seeds.
traj = (args.redwood / "trajectory.log").read_text().splitlines()
poses = [np.array([r.split() for r in traj[i+1:i+5]], dtype="f4") for i in range(0, 25, 5)]
results = {}
pictures = {}
modes = {
    "before": ("current", .006, 0, 1),
    "voxel_only": ("current", .008, 0, 1),
    "fixed": ("current", .008, 0, 0),
    "v7_matched": ("seven", .008, 0, 0),
    "v7": ("seven", .008, 5.5, 0),
    "four_ok": ("four", .0025, 5.5, 0),
}
for dataset, frame_ids, evaluate in (("redwood", "0134", 2), ("tum", "0", 0)):
    folder = work / dataset
    folder.mkdir(exist_ok=True)
    for i in range(5 if dataset == "redwood" else 1):
        if dataset == "redwood":
            image = Image.open(args.redwood / f"color/{i:05}.jpg").convert("RGB")
            depth = np.asarray(Image.open(args.redwood / f"depth/{i:05}.png"), dtype="f4") / 1000
            pose = poses[i]
        else:
            image = Image.open(args.tum / "TUM_color.png").convert("RGB")
            depth = np.asarray(Image.open(args.tum / "TUM_depth.png"), dtype="f4") / 5000
            pose = np.eye(4, dtype="f4")
        assert image.size == (640, 480) and depth.shape == (480, 640)
        ypix = ((np.arange(192) + .5) * 480 / 192).astype(int)
        xpix = ((np.arange(256) + .5) * 640 / 256).astype(int)
        depth[np.ix_(ypix, xpix)].tofile(folder / f"{i}.depth")
        pose.tofile(folder / f"{i}.pose")
        np.asarray(image.convert("RGBA").resize((384, 288), Image.Resampling.BILINEAR)).tofile(folder / f"{i}.rgba")
        y, cb, cr = image.convert("YCbCr").split()
        np.asarray(y).tofile(folder / f"{i}.Y")
        np.stack([np.asarray(c.resize((320, 240), Image.Resampling.BOX)) for c in (cb, cr)], -1).tofile(folder / f"{i}.UV")
        if i == evaluate:
            reference, zgt, c2w = np.asarray(image, dtype="f4") / 255, depth, pose
    valid = (zgt > .15) & (zgt < 4.5)
    stable = valid & (minimum_filter(zgt, 5) > .15) & ((maximum_filter(zgt, 5)-minimum_filter(zgt, 5)) < .03 + .02*zgt)
    bins = (stable.reshape(120, 4, 160, 4).mean(axis=(1, 3)) >= .75).ravel()
    results[dataset] = {}
    pictures[dataset] = {"reference": reference}
    for mode, (lib, voxel, far, raw_recovery) in modes.items():
        prefix = folder / mode
        run(work/"seed", work/(lib+".metallib"), folder, voxel, far, raw_recovery, frame_ids, prefix.with_suffix(".bin"))
        run(work/"render", "four" if mode == "four_ok" else "current", "rgbd", "1", "native", prefix, folder/f"{evaluate}.pose")
        g = np.fromfile(prefix.with_suffix(".bin"), "<f4").reshape(-1, 16)
        rgba = np.fromfile(prefix.with_suffix(".render"), "<f2").astype("f4").reshape(480, 640, 4)
        a = rgba[:, :, 3]
        composite = np.clip(rgba[:, :, :3] + .5*(1-a[..., None]), 0, 1)
        pictures[dataset][mode] = a
        if mode == "fixed":
            pictures[dataset]["valid"] = valid
        xyz = (g[:, :3] - c2w[:3, 3]) @ c2w[:3, :3]
        z = xyz[:, 2]
        x = np.rint(525 * xyz[:, 0]/z + 319.5).astype(int)
        y = np.rint(525 * xyz[:, 1]/z + 239.5).astype(int)
        inside = (z > 0) & (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
        x, y, z = x[inside], y[inside], z[inside]
        gt = zgt[y, x]
        err = z-gt
        good = stable[y, x]
        close = good & (abs(err) < .03 + .02*gt)
        front = good & (err < -(.03 + .02*gt))
        ids = y//4*160 + x//4
        has_near, has_front = (np.bincount(ids[m], minlength=19200)>0 for m in (close, front))
        sigma = np.exp(g[:,4])
        results[dataset][mode] = {
            "seeds": len(g), "sigma_under_5.9mm": int((sigma < .0059).sum()),
            "tangent_sigma_median_mm": float(np.median(sigma)*1000),
            "tangent_sigma_p90_mm": float(np.quantile(sigma, .90)*1000),
            "projected_beyond_4.5m": int((z > 4.5).sum()),
            "near_surface_zerr_p90_mm": float(np.quantile(abs(err[good & (abs(err) < .15)]), .90)*1000),
            "foreground_violation_pct": float(100*front.sum()/good.sum()),
            "competing_layers_stable_bins_pct": float(100*(has_near & has_front & bins).sum()/bins.sum()),
            "photo_psnr_valid_db": float(-10*np.log10(np.mean((composite[valid]-reference[valid])**2))),
            "photo_psnr_depth_edge_db": float(-10*np.log10(np.mean((composite[valid & ~stable]-reference[valid & ~stable])**2))),
            "holes_pct": {name: float(100*np.mean(a[m]<.5)) for name, m in
                          (("valid_depth", valid), ("stable_depth", stable), ("depth_edge", valid & ~stable), ("invalid_depth", ~valid))},
        }

report = {
    "method": "Apple GPU production densifiers, one launch per training image. Each ray sees empty input render; persistent voxel hash and supported historical depth apply. No optimization, TSDF or ARKit temporal smoothing. Confidence 2 wherever depth was nonzero. Input depth point-sampled to 256x192. All textured maps rendered by current detailed Metal shader at 640x480. 4-ok is a 3D Gaussian map rendered by its own shader. PSNR uses 50% gray under remaining transparency. Each mode is a fresh Metal run; concurrent voxel claims and same-depth blend order cause small repeat variation.",
    "split": "Redwood living-room1 synthetic, train 0,1,3,4; evaluate 2. TUM real Kinect, single capture, same-view evaluation. Both use fx=fy=525, cx=319.5, cy=239.5. No captured paired ARKit raw and smoothed depth.",
    "modes": "before uses previous v8 12GB voxel/recovery parameters with learned model disabled. voxel_only changes 6mm to 8mm. fixed additionally disables raw-only hole recovery as on the smoothed baseline. v7_matched uses the v7 shader with far fill disabled to isolate local texture initialization against the fixed 8mm geometry. v7 and four_ok are complete historical seeding shaders and parameters (including 5.5m far fill); multiple factors change.",
    "metrics": "Valid surface 0.15<z<4.5m. Stable pixel requires all 5x5 samples and range<3cm+2%z. Depth edge is remaining valid mask. Holes mean rendered alpha<0.5. 4x4 bins with >=75% stable pixels count as competing layers when both a center within 3cm+2%z and one farther in front project there. P90 absolute center depth error uses stable pixels and |error|<15cm. The center metrics cannot establish absence of ghosting.",
    "redwood_source": "https://www.open3d.org/docs/latest/python_api/open3d.data.SampleRedwoodRGBDImages.html",
    "tum_source": "https://www.open3d.org/docs/latest/python_api/open3d.data.SampleTUMRGBDImage.html",
    "results": results,
}
(work/"seed-baseline.json").write_text(json.dumps(report, indent=2)+"\n")

fig, axes = plt.subplots(2, 4, figsize=(12, 4.8), constrained_layout=True)
for row, (dataset, label) in enumerate((("tum", "TUM · measured, same view"), ("redwood", "Redwood · held-out view 2"))):
    pic = pictures[dataset]
    axes[row, 0].imshow(pic["reference"])
    axes[row, 0].set_title(label, fontsize=10)
    for col, mode in enumerate(("before", "fixed", "v7"), 1):
        # Render alpha on the original camera image with a consistent overlay showing only alpha<.5.
        # Missing measured depth and uncovered measured surfaces are colored independently.
        a = pic[mode]
        image = .35*pic["reference"] + .50*a[...,None]
        image[(a<.5) & pic["valid"]] = [1, .22, .06]
        image[(a<.5) & ~pic["valid"]] = [.17, .52, .85]
        axes[row, col].imshow(image)
        holes = results[dataset][mode]["holes_pct"]["valid_depth"]
        axes[row, col].set_title(f'{mode} · {holes:.2f}% measured holes', fontsize=10)
    for ax in axes[row]:
        ax.axis("off")
fig.suptitle("Low-opacity pixels (α < 0.5)  •  orange: measured surface  •  blue: no in-range depth", fontsize=13)
fig.savefig(work/"seed-baseline-coverage.png", dpi=145)

texture_comparison = {
    "method": "Same RGB-D frames, camera intrinsics, 8mm finest voxel, .75 scale factor, .4 opacity, no far fill, no recovery, same current textured display renderer. Only switch the densification shader between v7 and current. Camera ordering is native. For robustness compare the trends across reruns. The single TUM view has no holdout.",
    "reproduce": __doc__.splitlines()[-1],
    "synthetic_occlusion_check": "bash Tools/texelseedcheck/check.sh ../SplatSLAM_v7.0/SplatSLAM/Shaders ; inspect 'textured foreground edge' (smaller mean per-channel error is better). This controlled case separates true foreground colour from background behind the surfel.",
    "results": {
        dataset: {mode: {key: values[mode][key] for key in
                        ("seeds", "photo_psnr_valid_db", "photo_psnr_depth_edge_db", "holes_pct")}
                  for mode in ("fixed", "v7_matched")}
        for dataset, values in results.items()
    }
}
check = subprocess.run(["bash", str(here.parent/"texelseedcheck/check.sh"),
                        str(args.v7.resolve()/"SplatSLAM/Shaders")],
                       cwd=work, text=True, capture_output=True, check=True)
occlusion = re.findall(r"^(baseline|checked)  textured foreground edge\s+mean \|error\| (\S+)  max (\S+)",
                       check.stdout, flags=re.MULTILINE)
assert {tag for tag, *_ in occlusion} == {"baseline", "checked"}
texture_comparison["foreground_edge_fixture"] = {
    tag: {"mean_absolute_channel_error": float(mean), "maximum_absolute_channel_error": float(maximum)}
    for tag, mean, maximum in occlusion
}
(work / "seed-texture-ab.json").write_text(json.dumps(texture_comparison, indent=2) + "\n")
