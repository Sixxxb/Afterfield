"""Draw annotated nearest-neighbor crops from the sweep's native Metal readback."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("output_png", type=Path)
args = parser.parse_args()
fig, axes = plt.subplots(2, 3, figsize=(10.3, 5.8), facecolor="#f8f9f7")
fig.subplots_adjust(left=0.075, right=0.975, bottom=0.15, top=0.78, hspace=0.57, wspace=0.15)
fig.text(0.075, 0.94, "A grazing surfel disappears with corner interpolation",
         fontsize=18, color="#152621", weight="bold")
fig.text(0.075, 0.885, "M4 Metal readback  |  640 × 480 synthetic view  |  18 cm  |  90.0573°  |  no camera blend",
         fontsize=10, color="#435a50")

for column, (file, title) in enumerate([("before", "Before · interpolated"), ("fixed", "After · per pixel"),
                                        ("reference", "v7 reference")]):
    rgba = np.fromfile(args.directory / (file + ".rgba32f"), dtype=np.float32).reshape(480, 640, 4)
    for row, y in enumerate([42, 400]):
        ax = axes[row, column]
        x = 320
        patch = rgba[y-7:y+8, x-16:x+16]
        ax.imshow(np.clip(patch[:, :, :3], 0, 1), interpolation="nearest", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        if row == 0:
            ax.set_title(title, fontsize=12, weight="bold", pad=7, color="#243b30")
        if column == 0:
            ax.set_ylabel(f"y = {y}", fontsize=10, color="#435a50")
        r, g, b, alpha = rgba[y, x]
        ax.set_xlabel(f"RGB {r:.2f}, {g:.2f}, {b:.2f}    α {alpha:.2f}", fontsize=9,
                      labelpad=6, color="#243b30")
fig.text(0.075, 0.043, "Each panel shows the same 32 × 15 source pixels around x = 320. "
         "The red and cyan are stored in the surfel’s 4 × 4 texture.", fontsize=9, color="#435a50")
fig.savefig(args.output_png, dpi=150)
