#!/bin/bash
set -e
SRC=${SRC:-afterfield-demo.MP4}; O=/tmp/vid/tseg; P=/tmp/vid/panels; mkdir -p $O
still() { ffmpeg -y -loglevel error -loop 1 -t $2 -i $P/$1.png -vf "fps=30,format=yuv420p" -c:v libx264 -crf 19 $O/$3.mp4; }
phone() { # panel start end speed out
  ffmpeg -y -loglevel error -loop 1 -i $P/$1.png -ss $2 -to $3 -i $SRC -an -filter_complex \
  "[1:v]setpts=(PTS-STARTPTS)/$4,fps=30,scale=-2:1000[ph];[0:v][ph]overlay=200:40:shortest=1,format=yuv420p[v]" \
  -map "[v]" -c:v libx264 -crf 19 -r 30 $O/$5.mp4; }
still p_title 3 t00
phone p_scan 3 30 4 t01
phone p_portal 30 52 2.5 t02
ffmpeg -y -loglevel error -loop 1 -i $P/p_cmp.png -framerate 3 -i /tmp/w2/cmp/f%03d.png -filter_complex \
 "[1:v]scale=-2:860,fps=30[c];[0:v][c]overlay=(W-w)/2:140:shortest=1,format=yuv420p[v]" -map "[v]" -c:v libx264 -crf 19 -r 30 $O/t03.mp4
still p_traj 6 t04
phone p_explore 60 110 6 t05
phone p_fx 112 142 3 t06
still p_end 3 t07
cd $O; rm -f list.txt; for s in t00 t01 t02 t03 t04 t05 t06 t07; do echo "file '$O/$s.mp4'" >> list.txt; done
ffmpeg -y -loglevel error -f concat -safe 0 -i list.txt -c copy /tmp/vid/afterfield-tech-16x9.mp4
ffprobe -v error -show_entries format=duration,size -of csv=p=0 /tmp/vid/afterfield-tech-16x9.mp4
