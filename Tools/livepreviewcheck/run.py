"""Compare live EWA and textured surfels on frozen maps. Requires macOS Metal, NumPy, Pillow and SciPy.

Prepare the public RGB-D samples once (use your local Redwood and TUM directories):

    python Tools/rgbdseedcheck/run.py --redwood REDWOOD --tum TUM --output PREPARED
    python Tools/rgbdseedcheck/seed-color.py --prepared PREPARED --redwood REDWOOD --tum TUM --output MAPS
    python Tools/livepreviewcheck/run.py --tum-map MAPS/tum/current --redwood-map MAPS/redwood/current \
        --poses PREPARED --tum-rgbd TUM --redwood-rgbd REDWOOD --out RESULTS

Metal seeding uses parallel voxel claims; regenerated fixtures can differ slightly.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import maximum_filter, minimum_filter, sobel


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--tum-map",
    required=True,
    type=Path,
    help="TUM .bin/.tex prefix, production-seeded in calibrated camera coordinates",
)
parser.add_argument(
    "--redwood-map",
    required=True,
    type=Path,
    help="Redwood .bin/.tex prefix, seeded with frames 0,1,3,4",
)
parser.add_argument(
    "--poses",
    required=True,
    type=Path,
    help="rgbdseedcheck output with tum/0.pose and redwood/{0,2}.pose",
)
parser.add_argument(
    "--tum-rgbd", required=True, type=Path, help="directory containing TUM_color.png and TUM_depth.png"
)
parser.add_argument(
    "--redwood-rgbd",
    required=True,
    type=Path,
    help="directory containing color/NNNNN.jpg and depth/NNNNN.png",
)
parser.add_argument(
    "--out", required=True, type=Path, help="output directory for live-texture-ab.png/.json"
)
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
inputs = {"tum": args.tum_map.resolve(), "redwood": args.redwood_map.resolve()}
args.out.mkdir(parents=True, exist_ok=True)

views = {}
reference = {}
output = {
    "gpu": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
    "render": "Production EWA and detailed Metal, premultiplied RGB over black. Color range 0–1. Identical map, pose and intrinsics. Source-ID tie break for image metrics.",
    "coverage": "Valid reference depth (0.15, 4.5) m and alpha > 0.80 in both EWA and detailed + texture.",
    "stable": "Covered pixels with 5x5 depth range < 0.03 + 0.02*depth metres.",
    "edge": "Stable pixels where RGB reference Rec.709 luma Sobel magnitude /8 exceeds 0.052.",
    "timing": "Native GPU sort. 10 warm-up frames, 32 timed. Sum of projection/sort and draw/composite command-buffer GPU execution. Excludes mapping, host delays and display vsync.",
    "fixtures": {},
    "frames": {},
    "timings_ms": {},
}
shaders = root / "SplatSLAM/Shaders"


def run(args, cwd, env=None):
    return subprocess.run(
        [str(a) for a in args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout


with tempfile.TemporaryDirectory(prefix="afterfield-live-ab-") as folder:
    w = Path(folder)
    (w / "native").mkdir()
    objects = []
    for name in ["Display", "LegacyLive", "RadixSort"]:
        obj = w / f"{name}.air"
        objects.append(obj)
        run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.0",
                "-I",
                shaders,
                "-c",
                shaders / f"{name}.metal",
                "-o",
                obj,
            ],
            w,
        )
    run(["xcrun", "-sdk", "macosx", "metallib", *objects, "-o", "native/live.metallib"], w)
    (w / "native/detailed.metallib").symlink_to("live.metallib")
    # Only the temporary host harness changes. Every shader, camera projection, draw and blend is production.
    s = (root / "Tools/fixedview/render.swift").read_text()

    def replace(old, new):
        global s
        if s.count(old) != 1:
            raise RuntimeError(f"fixedview harness changed at {old!r}")
        s = s.replace(old, new)

    replace(
        "let calls = rgbd ? 1 : 4",
        """let benchmarking = ProcessInfo.processInfo.environment["BENCH"] == "1"
let calls = benchmarking ? 42 : (rgbd ? 1 : 4)
var timing:[(Double,Double)] = []""",
    )
    replace(
        "fp.useTex = 1", 'fp.useTex = ProcessInfo.processInfo.environment["NO_TEXTURE"] == "1" ? 0 : 1'
    )
    replace(
        "  if rgbd {\n    var rgba",
        """  if benchmarking {
    if i>=10 {timing.append(((cb.gpuEndTime-cb.gpuStartTime)*1000,(renderCB.gpuEndTime-renderCB.gpuStartTime)*1000))}
    continue
  }
  if rgbd {
    var rgba""",
    )
    replace('mapPrefix + ".render"', '"ab.render"')
    s += """
if benchmarking {
 let tot=timing.map{$0.0+$0.1}.sorted()
 print("timing",tot[tot.count/2],tot[tot.count*9/10])
}
"""
    (w / "ab.swift").write_text(s)
    run(
        [
            "xcrun",
            "swiftc",
            "-O",
            "-import-objc-header",
            root / "SplatSLAM/SplatSLAM-Bridging-Header.h",
            "ab.swift",
            "-o",
            "ab",
        ],
        w,
    )
    for ds, prefix in inputs.items():
        tex = np.fromfile(str(prefix) + ".tex", "<f4").reshape(-1, 48)
        output["fixtures"][ds] = {
            "map_count": len(tex),
            "fraction_with_abs_texel_gt_0.0001": float((np.max(abs(tex), axis=1) > 0.0001).mean()),
            "source": (
                "Real TUM Kinect desk; one RGB-D seed frame"
                if ds == "tum"
                else "Synthetic Redwood living room; four RGB-D seed frames"
            ),
        }
    for ds, i in [("tum", 0), ("redwood", 0), ("redwood", 2)]:
        tag = f"{ds}-{i}"
        reference[tag] = Image.open(
            args.tum_rgbd / "TUM_color.png" if ds == "tum" else args.redwood_rgbd / f"color/{i:05}.jpg"
        ).convert("RGB")
        ref = np.asarray(reference[tag], dtype="f4") / 255
        depth = np.asarray(
            Image.open(
                args.tum_rgbd / "TUM_depth.png"
                if ds == "tum"
                else args.redwood_rgbd / f"depth/{i:05}.png"
            ),
            dtype="f4",
        ) / (5000 if ds == "tum" else 1000)
        pose = (args.poses / ds / f"{i}.pose").resolve()
        variants = {}
        for model in ["ewa", "detail_base", "detail_tex", "ewa_70", "detail_tex_70"]:
            mode = "live" if model.startswith("ewa") else "detailed"
            scale = "0.7" if model.endswith("70") else "1"
            cmd = [w / "ab", mode, "rgbd", scale, "native", inputs[ds], pose]
            env = {
                **os.environ,
                "AFTERFIELD_TEST_STABLE_ORDER": "1",
                "NO_TEXTURE": str(int(model == "detail_base")),
                "BENCH": "0",
            }
            env.pop("AFTERFIELD_TEST_FX_UNIFORMS", None)
            run(cmd, w, env)
            image = np.fromfile(w / "ab.render", "<f2").astype("f4")
            if scale == "1":
                variants[model] = image.reshape(480, 640, 4)
            else:
                image = image.reshape(336, 448, 4)
                variants[model] = np.stack(
                    [
                        np.asarray(
                            Image.fromarray(image[:, :, k]).resize((640, 480), Image.Resampling.BILINEAR)
                        )
                        for k in range(4)
                    ],
                    axis=-1,
                )
            if scale == "1" and (ds == "tum" or i == 2):
                for bench_scale in ["1", "2"]:
                    cmd[3] = bench_scale
                    log = run(cmd, w, {**env, "BENCH": "1", "AFTERFIELD_TEST_STABLE_ORDER": "0"})
                    _, median, p90 = next(
                        line for line in log.splitlines() if line.startswith("timing ")
                    ).split()
                    output["timings_ms"][
                        f"{tag}-{model}-" + ("640x480" if bench_scale == "1" else "1280x960")
                    ] = {"p50": float(median), "p90": float(p90)}
        views[tag] = variants
        m = (
            (depth > 0.15)
            & (depth < 4.5)
            & (variants["ewa"][:, :, 3] > 0.8)
            & (variants["detail_tex"][:, :, 3] > 0.8)
        )
        stable = m & (maximum_filter(depth, 5) - minimum_filter(depth, 5) < 0.03 + 0.02 * depth)

        def grad(rgb):
            luma = rgb[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722])
            return np.hypot(sobel(luma, axis=0), sobel(luma, axis=1)) / 8

        gradref = grad(ref)
        edge = stable & (gradref > 0.052)
        row = {
            "view": "held out" if ds == "redwood" and i == 2 else "seed view",
            "common_pixels": int(m.sum()),
            "stable_pixels": int(stable.sum()),
            "edge_pixels": int(edge.sum()),
            "models": {},
        }
        for label, a in variants.items():
            diff = (a[:, :, :3] - ref) ** 2
            g = grad(a)[edge]
            row["models"][label] = {
                **{
                    f"{name}_psnr_db": float(-10 * np.log10(diff[mask].mean()))
                    for name, mask in [("common", m), ("stable", stable), ("edge", edge)]
                },
                "edge_gradient_mae_8bit": float(abs(g - gradref[edge]).mean() * 255),
                "edge_gradient_ratio": float(g.sum() / gradref[edge].sum()),
            }
        output["frames"][tag] = row

plate = Image.new("RGB", (1290, 749), "#151816")
draw = ImageDraw.Draw(plate)
font = lambda n: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", n)
draw.text((26, 16), "What changes at Finish?", font=font(31), fill="#e9efdf")
draw.text(
    (26, 66),
    "Same frozen Gaussians, calibrated camera, and 640 × 480 output for all three renders",
    font=font(18),
    fill="#d4d8d2",
)
for i, title in enumerate(
    ["Reference RGB", "Live EWA, base colour", "Detailed without texture", "Detailed with 4 × 4 texture"]
):
    draw.text((26 + i * 316, 112), title, font=font(19), fill="#c1ff62")
for i, (tag, crop, name) in enumerate(
    [
        ("tum-0", (105, 111, 308, 249), "TUM Kinect desk · captured input view"),
        ("redwood-2", (0, 100, 202, 238), "Redwood synthetic room · independent held-out view"),
    ]
):
    top = 153 + i * 285
    draw.text((26, top), name, font=font(16), fill="#b7c0b4")
    for j, model in enumerate(["ref", "ewa", "detail_base", "detail_tex"]):
        im = (
            reference[tag]
            if model == "ref"
            else Image.fromarray(np.uint8(np.clip(views[tag][model][:, :, :3] * 255 + 0.5, 0, 255)))
        )
        plate.paste(im.crop(crop).resize((300, 204), Image.Resampling.NEAREST), (26 + j * 316, top + 36))
draw.text(
    (26, 717),
    "Reference and render crops are enlarged equally. All metrics use the original full frame.",
    font=font(16),
    fill="#b7c0b4",
)
plate.save(args.out / "live-texture-ab.png")
(args.out / "live-texture-ab.json").write_text(json.dumps(output, indent=2) + "\n")
