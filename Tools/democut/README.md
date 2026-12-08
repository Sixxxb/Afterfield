# democut: demo videos from a scan

Scripts that turn one exported scan (Settings → record dataset → export) plus a screen recording into the comparison media in [`media/`](../../media).

1. Render the phone's map at every keyframe pose with the CPU twin:
   ```sh
   python3 Tools/sim/prepare_dataset.py splatslam <export dir> out/scan --count 2000
   DUMP_ALL=1 EVAL_PERVIEW=1 Tools/sim/splatsim out/scan --ply <export dir>/map.ply \
       --eval-only --eval-res 960x720 --dump dump > eval.txt
   ```
   Numbers are train-view (every exported frame is a keyframe). For held-out views use `--holdout-every N` on a full replay.
2. `slider.py dump eval.txt frames/ 2.5` → wipe slider (camera left, 3DGS right), then `ffmpeg -framerate 30 -i frames/s%04d.jpg slider.mp4`.
3. `cmp.py dump eval.txt frames/` → side-by-side frames with per-view PSNR / SSIM.
4. `traj.py <export dir> trajectory.png` → top-down Gaussians + ARKit raw vs. refined poses (needs matplotlib).
5. `panels.py` + `hero.sh` / `tech.sh` → 9:16 and 16:9 cuts (ffmpeg; source times are for the Dec 2026 dorm recording, adjust per take; scratch paths under /tmp).
