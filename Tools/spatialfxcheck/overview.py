"""Render the measured TUM desk seed map from the fixed Kinect viewpoint using production Metal."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("tum_directory", type=Path, help="TUM output directory from rgbdseedcheck (fixed.bin, fixed.tex, 0.pose)")
parser.add_argument("image", type=Path, help="Destination PNG")
parser.add_argument("--check-wave-support", action="store_true",
                    help="Check all RGBA channels beyond the union of the wave's original/deformed footprints")
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
shaders = root / "SplatSLAM/Shaders"
source = args.tum_directory.resolve()
pose = np.fromfile(source / "0.pose", "<f4").reshape(4, 4)
if not np.allclose(pose, np.eye(4)):
    parser.error("This comparison uses the original TUM seed reference frame (identity camera-to-world).")

with tempfile.TemporaryDirectory(prefix="afterfield-fx-overview-") as temp:
    work = Path(temp)
    (work / "native").mkdir()
    (work / "out").mkdir()
    def run(*command, env=None):
        subprocess.run([str(x) for x in command], cwd=work, check=True, env=env)

    objects = []
    for name in ("Display", "LegacyLive", "RadixSort", "SpatialFX"):
        obj = work / (name + ".air")
        run("xcrun", "-sdk", "macosx", "metal", "-std=metal3.0", "-I", shaders,
            "-c", shaders / (name + ".metal"), "-o", obj)
        objects.append(obj)
    run("xcrun", "-sdk", "macosx", "metallib", *objects, "-o", work / "native/live.metallib")
    run("xcrun", "swiftc", "-O", "-import-objc-header", root / "SplatSLAM/SplatSLAM-Bridging-Header.h",
        root / "Tools/fixedview/render.swift", "-o", work / "render")

    # Change basis from right/down/forward to right/up/back for both the map and camera.
    data = np.fromfile(source / "fixed.bin", "<f4").reshape(-1, 16)
    count = len(data)
    data[:, 1:3] *= -1
    w, x, y, z = data[:, 8:12].copy().T
    data[:, 8:12] = np.stack([-x, w, -z, y], axis=1)
    data.tofile(work / "scene.bin")
    (work / "scene.tex").symlink_to(source / "fixed.tex")
    np.diag([1, -1, -1, 1]).astype("<f4").tofile(work / "view.pose")

    def render(mode, name):
        env = os.environ.copy()
        env.pop("AFTERFIELD_TEST_FX_UNIFORMS", None)
        env["AFTERFIELD_TEST_STABLE_ORDER"] = "1" if args.check_wave_support else "0"
        if mode:
            uniforms = bytearray(208)
            struct.pack_into("<IIff", uniforms, 0, mode, 1, .58, 0)
            # The centre of the input Kinect depth map reads 2.184 m.
            struct.pack_into("<4f", uniforms, 16, .001, -.002, -2.184, 1.1)
            struct.pack_into("<4f", uniforms, 32, 0, 0, -1, .82)
            struct.pack_into("<4f", uniforms, 48, 0, 0, 0, 1)
            struct.pack_into("<4f", uniforms, 64, 0, 0, -1, .45)
            struct.pack_into("<8f", uniforms, 80, 0, 0, -.30, 0, 3.2, .16, .22, 1.6)
            (work / "uniforms.bin").write_bytes(uniforms)
            env["AFTERFIELD_TEST_FX_UNIFORMS"] = str(work / "uniforms.bin")
        run(work / "render", "live", "rgbd", "1", "native", work / name, work / "view.pose", env=env)
        return np.fromfile(work / (name + ".render"), "<f2").reshape(480, 640, 4)

    frames = [render(mode, "scene").astype("f4") for mode in range(4)]
    if args.check_wave_support:
        radius = np.linalg.norm(data[:, :3] - [0, 0, -.30], axis=1)
        shell = np.abs(radius - 3.2*.58) <= np.sqrt(9.21034)*.22 + .0001
        data[shell].tofile(work / "shell.bin")
        np.fromfile(source / "fixed.tex", "<f4").reshape(count, 48)[shell].tofile(work / "shell.tex")
        outside = (render(0, "shell")[:, :, 3] == 0) & (render(1, "shell")[:, :, 3] == 0)
        covered = outside & (frames[0][:, :, 3] != 0)
        assert covered.any() and np.array_equal(frames[0][outside], frames[1][outside])
        print(f"{shell.sum():,}/{count:,} Gaussians within shell; {outside.sum():,} unaffected pixels "
              f"exactly equal, including {covered.sum():,} covered pixels.")

labels = [("Normal", "Frozen reference"), ("Shockwave", "0.58 s after a single transient"),
          ("Vortex", "1.1 m radius · strength 0.82"), ("Fold", "1.0 m hinge · curvature 0.45/m")]
cw, ch, margin, gap, top, title, bottom = 500, 375, 32, 20, 114, 44, 37
sheet = Image.new("RGB", (2*cw + gap + 2*margin, top + 2*(ch + title) + gap + bottom), "#151917")
draw = ImageDraw.Draw(sheet)
def font(size):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size)
draw.text((margin, 20), "Afterfield  /  Spatial FX", font=font(34), fill="#e9efdf")
chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
draw.text((margin, 65), f"Same captured depth map and calibrated Kinect view · {chip} Metal · {count:,} Gaussians",
          font=font(18), fill="#b5c0b2")
for idx, (heading, desc) in enumerate(labels):
    x, y = margin + (idx % 2)*(cw + gap), top + (idx // 2)*(title + ch + gap)
    draw.text((x, y-1), heading, font=font(22), fill="#c1ff62")
    draw.text((x+145, y+4), desc, font=font(15), fill="#c7cfc3")
    rgb = frames[idx][:, :, :3]
    tile = Image.fromarray(np.uint8(np.round(np.clip(rgb, 0, 1)*255)))
    sheet.paste(tile.resize((cw, ch), Image.Resampling.LANCZOS), (x, y+title))
    error = np.abs(rgb - frames[0][:, :, :3])
    print(f"{heading}: changed >2/255 {(error.max(2)>2/255).mean():.1%}, RGB MAE {error.mean()*255:.2f}/255")
draw.text((margin, sheet.height-26), "Public TUM RGB-D desk sample · Live EWA shader · GPU readback over black",
          font=font(14), fill="#b5c0b2")
sheet.save(args.image)
