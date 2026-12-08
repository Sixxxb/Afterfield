#!/bin/bash
set -e
SRC=${SRC:-afterfield-demo.MP4}; O=/tmp/vid/seg; T=/tmp/vid/txt
mkdir -p $O $T
FB=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
seg() { # name start end speed caption tag
  printf '%s' "$5" > $T/$1.txt; printf '%s' "$6" > $T/$1.tag.txt
  ffmpeg -y -loglevel error -ss $2 -to $3 -i $SRC -an -filter_complex "\
[0:v]setpts=(PTS-STARTPTS)/$4,fps=30,split[a][b];\
[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=40:2,eq=brightness=-0.25[bg];\
[b]scale=-2:1920[fg];[bg][fg]overlay=(W-w)/2:0,\
drawtext=fontfile=$FB:textfile=$T/$1.txt:fontsize=40:fontcolor=white:x=(w-tw)/2:y=300:box=1:boxcolor=black@0.55:boxborderw=22,\
drawtext=fontfile=$FB:textfile=$T/$1.tag.txt:fontsize=28:fontcolor=0xC6FF3D:x=(w-tw)/2:y=385:box=1:boxcolor=black@0.55:boxborderw=12[v]" \
  -map "[v]" -c:v libx264 -preset medium -crf 19 -pix_fmt yuv420p -r 30 $O/$1.mp4
}
seg s1 41 44 1   "Real-time Gaussian Splatting on iPhone" "LIVE · ON-DEVICE"
seg s2 3 30 4    "Scanning: the map grows as you move" "ONE TAKE · 4x"
seg s3 30 38 2   "Hold to reveal the Gaussian world" "LIVE · 2x"
seg s4 44 52 2   "...or open a rift into another one" "LIVE · 2x"
seg s5 60 90 6   "188,866 Gaussians. Fly around it." "ORBIT · 6x"
seg s6 92 110 6  "Walk mode: the phone is your camera" "WALK · 6x"
seg s7 112 118 3 "Send a wave through the room" "EFFECTS · 3x"
seg s8 121 127 3 "Fold the floor up" "EFFECTS · 3x"
seg s9 127 131 2 "Twist space with a vortex" "EFFECTS · 2x"
seg s10 133 142 3 "Drive a toy car on your own desk" "PLAY · 3x"
# end card
ffmpeg -y -loglevel error -f lavfi -i color=c=0x0c0c0e:s=1080x1920:d=3.5:r=30 -vf "\
drawtext=fontfile=$FB:text='AFTERFIELD':fontsize=96:fontcolor=0xC6FF3D:x=(w-tw)/2:y=700,\
drawtext=fontfile=$FB:text='Real-time Gaussian Splatting SLAM on iPhone':fontsize=40:fontcolor=white:x=(w-tw)/2:y=840,\
drawtext=fontfile=$FB:text='58 s scan · 188,866 Gaussians · fully on-device':fontsize=34:fontcolor=0xBBBBBB:x=(w-tw)/2:y=920,\
drawtext=fontfile=$FB:text='github.com/Sixxxb/afterfield':fontsize=38:fontcolor=white:x=(w-tw)/2:y=1060" \
 -c:v libx264 -crf 19 -pix_fmt yuv420p $O/s99.mp4
cd $O; rm -f list.txt; for s in s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s99; do echo "file '$O/$s.mp4'" >> list.txt; done
ffmpeg -y -loglevel error -f concat -safe 0 -i list.txt -c copy /tmp/vid/afterfield-hero-9x16.mp4
ffprobe -v error -show_entries format=duration,size -of csv=p=0 /tmp/vid/afterfield-hero-9x16.mp4
