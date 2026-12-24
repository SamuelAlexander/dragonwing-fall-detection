# Configs

`hrnet_settings.json` is Qualcomm's HRNet post-processing settings from the IMSDK samples
(`~/Downloads/qimsdk_samples`), with one change: `"confidence": 10.0` where the sample sets
51.0 (read on the board, 2026-12-09). At 51, people lying on the floor often
lost their whole pose; the rules judge each keypoint's own score instead.
