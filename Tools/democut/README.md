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
3. `grid.py docs/compare dump eval.txt` → `media/camera-vs-3dgs-grid.jpg` (2×2 static split) and the image pairs for the draggable page `docs/compare/index.html`. Pick the views in `V`.
4. `cmp.py dump eval.txt frames/` → side-by-side frames with per-view PSNR / SSIM.
5. `traj.py <export dir> trajectory.png` → top-down Gaussians + ARKit raw vs. refined poses (needs matplotlib).
6. Launch cut, keynote style:
   ```sh
   python3 Tools/democut/music.py raw.wav && ffmpeg -ss 1.2 -i raw.wav -af afade=t=in:d=0.3 -t 78.6 music.wav   # 100 BPM synth, bars on 1.2 + 2.4k s
   python3 Tools/democut/compose.py 16x9 recording.mp4 slider.mp4 music.wav launch-16x9.mp4   # app icon read from SplatSLAM/Assets.xcassets
   python3 Tools/democut/compose.py 9x16 recording.mp4 slider.mp4 music.wav launch-9x16.mp4
   ```
   Every clip plays at 1x; cuts sit on the bar grid (beat 0.6 s, bars at 1.2 + 2.4k s); shots run in recording order and scan shots carry a live timer. The timeline `T` at the top of
   `compose.py` holds the source times for the Dec 2026 dorm recording: change them for a new take.
