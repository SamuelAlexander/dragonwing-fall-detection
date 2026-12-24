#!/bin/bash
# Board smoke test, run inside the QIM SDK 2.1 container: YOLOX into HRNet pose on the
# NPU for one H.264 MP4, with each stage's text metadata dumped to a file, so the
# Python parser is written against what IMSDK really emits.
# Topology follows Qualcomm's gst-ai-daisychain-detection-pose sample: detections ride
# on the frames through a first qtimetamux, qtimlvconverter (roi-batch-cumulative)
# crops each detection for HRNet, and a second qtimetamux attaches the poses.
#
#   scripts/board/pose_dump.sh IN.mp4 OUT_DIR
set -euo pipefail
IN=${1:?input mp4}
OUT=${2:?output dir}
S=${SAMPLES:-/home/qimsdk/Downloads/qimsdk_samples}
# Paths inside the samples folder (checked on the board before the first run).
DET_MODEL=${DET_MODEL:-$S/models/yolox_quantized.tflite}
DET_LABELS=${DET_LABELS:-$S/labels/yolox.json}
POSE_MODEL=${POSE_MODEL:-$S/models/hrnet_pose_quantized.tflite}
POSE_LABELS=${POSE_LABELS:-$S/labels/hrnet_pose.json}
POSE_SETTINGS=${POSE_SETTINGS:-$S/labels/hrnet_settings.json}
mkdir -p "$OUT"
# TRACKER=1 inserts qtiobjtracker between the detector and the crops.
TRACK=""
[ "${TRACKER:-0}" = 1 ] && TRACK="! qtiobjtracker algo=bytetrack"
DELEGATE='external-delegate-path=libQnnTFLiteDelegate.so external-delegate-options="QNNExternalDelegate,backend_type=htp;"'

gst-launch-1.0 -e \
  filesrc location="$IN" ! qtdemux ! queue ! h264parse ! v4l2h264dec capture-io-mode=4 output-io-mode=4 \
    ! video/x-raw,format=NV12 ! queue ! tee name=t0 \
  t0. ! queue ! mux0. \
  t0. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue \
      ! qtimltflite delegate=external $DELEGATE model="$DET_MODEL" ! queue \
      ! qtimlpostprocess results=10 module=yolov8 labels="$DET_LABELS" settings="{\"confidence\": ${DET_CONF:-40.0}}" \
      ! text/x-raw $TRACK ! tee name=d \
  d. ! queue ! mux0. \
  d. ! queue ! filesink location="$OUT/detections.txt" \
  d. ! queue ! qtimlmetaparser module=json ! filesink location="$OUT/detections.json" \
  qtimetamux name=mux0 ! queue ! tee name=t1 \
  t1. ! queue ! mux1. \
  t1. ! queue ! qtimlvconverter mode=roi-batch-cumulative image-disposition=centre ! queue \
      ! qtimltflite delegate=external $DELEGATE model="$POSE_MODEL" ! queue \
      ! qtimlpostprocess results=1 module=hrnet labels="$POSE_LABELS" settings="$POSE_SETTINGS" \
      ! text/x-raw ! tee name=p \
  p. ! queue ! mux1. \
  p. ! queue ! filesink location="$OUT/poses.txt" \
  p. ! queue ! qtimlmetaparser module=json ! filesink location="$OUT/poses.json" \
  qtimetamux name=mux1 ! queue ! qtivoverlay ! queue \
      ! v4l2h264enc capture-io-mode=4 output-io-mode=5 ! h264parse ! mp4mux \
      ! filesink location="$OUT/overlay.mp4"
ls -la "$OUT"
