#!/bin/bash
# Re-encode clips for the board's decoder: H.264 MP4, yuv420p, at most 1920 wide, same
# frame rate, no audio. The board pipeline (qtdemux ! h264parse ! v4l2h264dec) takes
# nothing else, and the datasets come as AVI (CAUCAFall, GMDCSA-24) or 4K (Pexels).
#
#   scripts/to_h264.sh OUT_DIR clip1 [clip2 ...]
set -euo pipefail
out=${1:?output dir}; shift
mkdir -p "$out"
for f in "$@"; do
  name=$(basename "${f%.*}")
  dest="$out/$name.mp4"
  [ -s "$dest" ] && continue
  ffmpeg -nostdin -loglevel error -y -i "$f" -an -c:v libx264 -preset fast -crf 18 \
    -pix_fmt yuv420p -vf "scale='min(1920,iw)':-2" -movflags +faststart "$dest"
  echo "$dest"
done
