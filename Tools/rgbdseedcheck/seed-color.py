"""Compare old and current Gaussian base colours on exactly the same seeded points and texels.

Run run.py in this directory first. Pass its --output directory to --prepared and the same
public RGB-D image directories to --redwood and --tum. Requires Xcode, NumPy, Pillow and SciPy.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter, maximum_filter

here = Path(__file__).resolve().parent
root = here.parents[1]
shader_dir = root / "SplatSLAM/Shaders"
cli = argparse.ArgumentParser(description=__doc__)
for key in ["prepared", "redwood", "tum", "output"]:
    cli.add_argument("--" + key, type=Path, required=True)
args = cli.parse_args()
work = args.output.resolve()
prepared = args.prepared.resolve()
work.mkdir(exist_ok=True, parents=True)
(work / "native").mkdir(exist_ok=True)

def run(*cmd, **kwargs):
    subprocess.run([str(v) for v in cmd], cwd=work, check=True, **kwargs)

# Capture the original visible texel support alongside the normal seed export. The two
# display shaders consume only RGB; the CPU clears this diagnostic field before drawing.
shader = (shader_dir / "MapOps.metal").read_text()
marker = "g.color = float4(col.x, col.y, col.z, 0.0f);"
assert marker in shader
(work / "MapOps.metal").write_text(shader.replace(marker, marker.replace("0.0f", "float(trustedMask)"), 1))
for name in ["MapOps", "LegacyLive", "Display", "RadixSort"]:
    source = (work if name == "MapOps" else shader_dir) / (name + ".metal")
    run("xcrun", "-sdk", "macosx", "metal", "-std=metal3.0", "-O3", "-I", shader_dir, "-c", source,
        "-o", work / (name + ".air"))
run("xcrun", "-sdk", "macosx", "metallib", "MapOps.air", "-o", "seed.metallib")
for path in ["live", "detail"]:
    run("xcrun", "-sdk", "macosx", "metallib", "LegacyLive.air", "Display.air", "RadixSort.air",
        "-o", work / "native" / (path + ".metallib"))
run("xcrun", "swiftc", "-O", "-import-objc-header", root / "SplatSLAM/SplatSLAM-Bridging-Header.h",
    here.parent / "fixedview/render.swift", "-o", "render")
for cropped in [False, True]:
    source = (here / "seed.mm").read_text()
    if cropped:
        source = source.replace("{315, 315,", "{420, 420,").replace("{210, 210,", "{280, 280,")
    executable = "seed-cropped" if cropped else "seed"
    (work / (executable + ".mm")).write_text(source)
    run("xcrun", "-sdk", "macosx", "clang++", "-std=c++17", "-fobjc-arc", "-O2", "-I", shader_dir,
        "-framework", "Metal", "-framework", "Foundation", executable + ".mm", "-o", executable)

def center_crop(folder, output):
    output.mkdir(exist_ok=True)
    for i in range(5):
        for suffix, shape, dtype in [("Y", (480, 640), "u1"), ("UV", (240, 320, 2), "u1"),
                                     ("rgba", (288, 384, 4), "u1"), ("depth", (192, 256), "<f4")]:
            name = f"{i}.{suffix}"
            image = Image.fromarray(np.fromfile(folder / name, dtype).reshape(shape))
            w, h = image.size
            method = Image.Resampling.NEAREST if suffix == "depth" else Image.Resampling.BILINEAR
            np.asarray(image.crop((w//8, h//8, 7*w//8, 7*h//8)).resize((w, h), method)).tofile(output / name)
        (output / f"{i}.pose").write_bytes((folder / f"{i}.pose").read_bytes())

def stats(rgb, reference, mask):
    a, b = rgb[mask], reference[mask]
    delta = a - b
    chroma = np.ptp(a, axis=1) - np.ptp(b, axis=1)
    return dict(pixels=len(a), psnr_db=float(-10*np.log10((delta**2).mean())),
                rgb_mae_8bit=float(abs(delta).mean()*255), chroma_bias_8bit=float(chroma.mean()*255),
                excess_chroma_over_10_pct=float((chroma > 10/255).mean()*100),
                any_channel_at_99_5pct=float((a.max(axis=1) >= .995).mean()*100))

results = {}
for dataset, cropped in [("redwood", False), ("tum", False), ("redwood", True)]:
    folder = prepared / dataset
    frame = 2 if dataset == "redwood" else 0
    inputs = [0, 1, 3, 4] if dataset == "redwood" else [0]
    scene = dataset + ("-cropped" if cropped else "")
    destination = work / scene
    destination.mkdir(exist_ok=True)
    data = destination / "input" if cropped else folder
    if cropped:
        center_crop(folder, data)
    run(work / ("seed-cropped" if cropped else "seed"), "seed.metallib", data, ".008", "0", "0",
        "".join(map(str, inputs)), destination / "current.bin")
    g = np.fromfile(destination / "current.bin", "<f4").reshape(-1, 16)
    tex = np.fromfile(destination / "current.tex", "<f4").reshape(-1, 16, 3)
    supported = ((g[:, 15].astype("u4")[:, None] >> np.arange(16)) & 1).astype(bool)
    observed = g[:, None, 12:15] + tex
    count = supported.sum(axis=1)
    g[:, 15] = 0
    g.tofile(destination / "current.bin")
    old = g.copy()
    old[count > 0, 12:15] = ((observed * supported[:, :, None]).sum(axis=1) / count.clip(1)[:, None])[count > 0]
    old.tofile(destination / "old.bin")
    (np.clip(observed - old[:, None, 12:15], -.75, .75) * supported[:, :, None]).tofile(destination / "old.tex")

    if dataset == "redwood":
        reference = np.asarray(Image.open(args.redwood / f"color/{frame:05}.jpg").convert("RGB"), "f4") / 255
        z = np.asarray(Image.open(args.redwood / f"depth/{frame:05}.png"), "f4") / 1000
    else:
        reference = np.asarray(Image.open(args.tum / "TUM_color.png").convert("RGB"), "f4") / 255
        z = np.asarray(Image.open(args.tum / "TUM_depth.png"), "f4") / 5000
    valid = (z > .15) & (z < 4.5)
    stable = (minimum_filter(z, 5) > .15) & ((maximum_filter(z, 5)-minimum_filter(z, 5)) < .03+.02*z)
    yy, xx = np.mgrid[:480, :640]
    camera = np.stack([(xx-319.5)*z/525, (yy-239.5)*z/525, z, np.ones_like(z)], axis=-1)
    pose = lambda i: np.fromfile(folder / f"{i}.pose", "<f4").reshape(4, 4)
    world = camera @ pose(frame).T
    inside = np.zeros_like(valid)
    for i in inputs:
        p = world @ np.linalg.inv(pose(i)).T
        x, y = [525*p[:, :, k]/p[:, :, 2].clip(1e-4)+c for k, c in [(0, 319.5), (1, 239.5)]]
        bx, by = (80, 60) if cropped else (0, 0)
        inside |= (x >= bx) & (x <= 639-bx) & (y >= by) & (y <= 479-by) & (p[:, :, 2] > .15)

    results[scene] = {}
    for path in ["live", "detail"]:
        results[scene][path] = {}
        alpha = None
        for mode in ["old", "current"]:
            prefix = destination / mode
            run(work / "render", path, "rgbd", "1", "native", prefix, folder / f"{frame}.pose",
                env={**os.environ, "AFTERFIELD_TEST_STABLE_ORDER":"1"})
            rendered = np.fromfile(prefix.with_suffix(".render"), "<f2").astype("f4").reshape(480, 640, 4)
            if alpha is None:
                alpha = rendered[:, :, 3]
            else:
                np.testing.assert_array_equal(rendered[:, :, 3], alpha)
            rgb = rendered[:, :, :3].clip(0, 1)
            masks = {"depth_valid":valid, "stable_opaque_inside":valid & stable & inside & (alpha >= .75),
                     "outside_input_fov":valid & ~inside, "outside_input_fov_opaque":valid & ~inside & (alpha >= .75)}
            results[scene][path][mode] = {key:stats(rgb, reference, mask) for key, mask in masks.items() if mask.any()}
results["_method"] = {
    "reference": "Original 640×480 RGB photographs, floating-point premultiplied map over black.",
    "redwood": "Four RGB-D seed frames 0, 1, 3, 4; evaluate unseen frame 2.",
    "tum": "One seed frame and its source camera. This is same-view evaluation.",
    "cropped": "Center 75% of each input width and height, rescaled with matched intrinsics; full held-out evaluation.",
    "control": "Identical geometry, pose, depth order, alpha and grid; no online optimizer. Only per-seed base RGB and its residual reference change.",
    "chroma": "Maximum minus minimum sRGB channel. Excess above reference by more than 10/255.",
}
(work / "seed-color-fidelity.json").write_text(json.dumps(results, indent=2)+"\n")
