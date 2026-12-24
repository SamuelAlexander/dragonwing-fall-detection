#!/bin/bash
# Download the RTMDet-m person detector (and AI Hub's HRNet) from Qualcomm AI Hub Models'
# public HRNetPose w8a8 release, v0.68.0, into models/hrnet_pose_w8a8/. About 48 MB.
# The app's pose model, hrnet_pose_quantized.tflite, comes with Qualcomm's IMSDK samples.
#
#   ./scripts/get_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
url=https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/hrnet_pose/releases/v0.68.0/hrnet_pose-tflite-w8a8.zip
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 3 -o "$tmp/hrnet.zip" "$url"
unzip -q "$tmp/hrnet.zip" -d "$tmp"
mkdir -p models/hrnet_pose_w8a8
cp "$tmp"/hrnet_pose-tflite-w8a8/* models/hrnet_pose_w8a8/
ls -l models/hrnet_pose_w8a8
