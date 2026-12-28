# Catch falls and bed exits without showing the patient

Pose on the NPU raises fall and bed-exit alerts over MQTT: 22 of 25 unseen falls caught, 50 FPS on 1080p video, no camera footage kept.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Qualcomm IMSDK 2.1 (QIM SDK 2.1), the Python Docker image, GStreamer from Python  
**Models:** RTMDet-m person detector and HRNet pose, both w8a8 from Qualcomm AI Hub and the IMSDK samples, no training  
**Difficulty:** Intermediate  
**Time:** About 2 hours, most of it downloads  
**Repository:** https://github.com/SamuelAlexander/dragonwing-fall-detection

> This is a demo for learning, not a medical device. It looks at body pose only and measures no vital signs. It has been tested on public datasets of people simulating falls and on stock clips, never on patients. Do not rely on it to keep anyone safe.

The big downloads are the 1 GB IMSDK container on the board (4 GB once unpacked) and the 8.3 GB test dataset on your computer. To try the rules first, without a board or either download, go to [Step 6](#step-6-optional-test-the-rules-on-your-computer): it re-scores 50 recorded clips on any computer in a few seconds.

![A simulated fall in a room filmed from a high corner, in four numbered panels: 1, a blue box around the person with the detector's score; 2, the 17 keypoints of the pose model; 3, the hips' drop and the torso's tilt drawn on the person with two meters against their alert lines; 4, the privacy view, a skeleton on black with its left and right sides in two calm colors that turns amber, Checking, with a down timer, then red with a solid red Fall chip](images/hero.gif)

This guide builds a room monitor that raises an alert when someone falls and stays down, or gets out of bed, and sends it over MQTT. A person detector and a pose model run on the NPU of a Dragonwing IQ-9075, and a few rules in Python decide what each pose means. The camera image stays on the board: what goes out is JSON, and what a person can look at is a skeleton on black.

## The problem

In a care home or a hospital ward at night, a resident who falls, or who gets out of bed alone when they shouldn't, may not be found until the next round. Pressure mats and wearable buttons help, but a mat only covers the bed and a button only works if the person presses it.

A camera sees the whole room, which is also its problem: nobody wants a video feed of a bedroom. So this project keeps the video on the board. The camera's frames go through the IQ-9075's hardware and are never written to a file or sent anywhere unless you ask for a debug video. What leaves the board is JSON, each frame's people and an event when something happens, never an image. For anyone who needs to look, the app draws a privacy view, skeletons on black, not the room.

What the board has to work out is harder than "is someone lying down". People lie down in bed, sit on the floor, kneel, bend to pick things up and do push-ups. A fall is someone going down fast from upright and staying down, so the app watches each person's pose over time.

What you'll learn:

- Chaining two models in IMSDK: a person detector, then a pose model on a crop of every person, both on the NPU
- Reading IMSDK's pose metadata in Python and joining each pose to its person
- Rules for a fall and a bed exit on top of 17 body keypoints, and how to test them on recorded runs without the board
- A privacy view drawn by your code, so the camera image is never stored or shown
- Measuring it: per-model latency, the whole pipeline, a CPU baseline and false alarms on data the rules were not tuned on

## See it in action

The clip at the top is subject 6 of the CAUCAFall dataset (credits at the end), a person who walks in and falls forward, from the board's run in the evaluation below. Each panel is one stage of the app: (1) RTMDet finds the person, (2) HRNet places 17 keypoints, (3) the fall rule measures how far the hips dropped in the last 1.5 seconds and how far the torso tilts from upright, each against its alert line, and (4) the privacy view shows the result. While the person is up, the skeleton is drawn in two calm colors, one for each side. When the hips drop past their line it turns amber, the status reads "Checking" and a timer counts how long the person stays down. After 2.5 seconds on the floor it turns red, the status reads "Fall", and the board publishes one event over MQTT:

```json
{"event": "fall", "track": 2, "t": 6.65, "trigger": "drop", "since_drop_s": 2.5}
```

On the board, the app draws only panel 4, without the down timer, and writes the camera image only when you ask for a debug video. I made the whole clip on my computer from the board's keypoints with `scripts/explainers.py`, which runs the same rules again; `results/explainers/README.md` has the commands for these pictures. This guide runs the app on recorded video; Going further says how to connect a live camera.

## Why this stack

**Dragonwing IQ-9075.** The board has a hardware video codec, an Adreno GPU, a Hexagon NPU and eight CPU cores, and runs Ubuntu 24.04. Every frame needs all four: decoding, cropping and resizing, two neural networks, and the decision.

**IMSDK.** Qualcomm's Intelligent Multimedia SDK is a set of GStreamer plugins, one per job, each running on the hardware built for it. The frames stay in hardware memory from the decoder to the encoder, and your code only reads the results.

**RTMDet and HRNet.** HRNet estimates 17 keypoints (eyes, shoulders, hips, knees, ankles and so on) for one person in a crop, so a detector has to find the people first. IMSDK's own samples use YOLOX for that, but in my tests YOLOX missed people lying on the floor. On the last frame of the 17 GMDCSA-24 falls that my YOLOX run on a computer missed, its best person score had a median of 0.04 (0.06 in float), below its 0.4 threshold on 16 of 17. The RTMDet-m person detector that Qualcomm AI Hub ships with HRNet scored the same frames at a median of 0.39, at or above its 0.25 threshold on 16 of 17. Both are w8a8, quantized for the NPU. The source models are Apache-2.0 (RTMDet) and MIT (HRNet); check the terms of the compiled files on [AI Hub's HRNetPose page](https://huggingface.co/qualcomm/HRNetPose) and in Qualcomm's IMSDK samples before you ship them.

If the NPU, the QNN delegate or w8a8 are new to you, [the first guide of this series](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu) explains them, and [the unattended-luggage guide](https://github.com/SamuelAlexander/dragonwing-unattended-luggage) introduces IMSDK with a single model.

## How this works

![How it works, titled A fall alarm that never shows the room, in three panels of one card per step with where it runs. Left, the room camera, high in a corner. Middle, the Dragonwing IQ-9075 running Qualcomm IMSDK in Docker: Decode, v4l2h264dec, on the video codec; beside the frame's path, Resize, qtimlvconverter, on the GPU, Detect, qtimltflite with RTMDet, on the NPU, and Parse, qtimlpostprocess, on the CPU; Crop, qtimlvconverter, each box to 256x192, on the GPU; Pose, qtimltflite with HRNet, on the NPU; fall_app.py, your code, on the CPU, with its rules in amber and red: down fast, Checking, then 2.5 s down, Fall; bed empty, the clock runs, then 3 s, Bed exit; Publish, qtimsgpub, JSON events over MQTT, on the CPU; and Encode view, appsrc and v4l2h264enc, on the video codec. A red arrow leads from Publish to the nurse station, never an image, where a solid red card reads Fall, Room 1, 2.5 s after the drop, beside the fallen skeleton. A blue arrow leads from Encode view to the privacy view, a red skeleton on black under a red Fall chip, framed in red, with the status words it can show: Fall and Bed exit in red, the alerts; Checking and Bed empty in amber; All clear in green](images/how-it-works.png)

On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).

Every frame takes two passes through the NPU. First the whole frame, shrunk to 640x640, goes through RTMDet, which finds the people. Then `qtimlvconverter` cuts a crop out of the frame for every box, and HRNet estimates the 17 keypoints of the person in each crop. Python reads two small streams of text, the boxes and the poses, never the pixels. It joins each pose to its box, tracks each person from frame to frame, runs the rules, draws the privacy view and hands events to IMSDK's MQTT plugin.

### The pipeline, element by element

In GStreamer, a pipeline is a chain of elements that pass buffers along, and a `tee` splits one stream into two. These are the IMSDK elements the app uses, in the order a frame meets them:

| Element | What it does here | Runs on |
|---|---|---|
| `v4l2h264dec` | Decodes the H.264 video | Video codec |
| `qtimlvconverter` (whole frame) | Shrinks the frame to RTMDet's 640x640 input | GPU |
| `qtimltflite` | Runs RTMDet through the QNN delegate | NPU |
| `qtimlpostprocess module=yolov8` | Turns RTMDet's three output tensors into boxes with labels | CPU |
| `qtimetamux` | Attaches the boxes to their frame | CPU |
| `qtimlvconverter mode=roi-batch-cumulative` | Crops each box and scales it to HRNet's 256x192 input | GPU |
| `qtimltflite` | Runs HRNet on each crop | NPU |
| `qtimlpostprocess module=hrnet` | Turns HRNet's heatmaps into 17 keypoints | CPU |
| `appsink` (twice) | Hands the boxes and the poses to Python | CPU |
| `qtimsgpub` (with `--mqtt`) | Publishes each frame's people and every event as JSON over MQTT | CPU |
| `appsrc`, `v4l2h264enc` (with `--view`) | Encodes the privacy view that Python draws | Video codec |
| `v4l2h264enc ! fakesink` | Ends the camera image's path: encoded and thrown away. With `--output`, the MP4 is kept as a debug video, through `qtivoverlay` | Video codec |

`qtimlpostprocess module=yolov8` accepts any detector with three outputs: boxes, scores and class indices. That is the format AI Hub exports for both YOLOX and RTMDet, so swapping the detector is a change of model file.

The pose stage crops every box, not only people. RTMDet is a COCO detector with 80 classes, so chairs, TVs and beds get a crop and an HRNet run too (4.6 crops a frame on Qualcomm's 1080p sample video). Python drops those poses. Filtering the boxes in Python before the crops would be cheaper, but text pushed back into `qtimetamux` from Python never became crops in my tests with QIM SDK 2.1, so the boxes go into the crop stage straight from `qtimlpostprocess`.

### What reaches Python

The boxes arrive as one text buffer per frame, the same record the luggage guide parses. The poses arrive as one text buffer per crop. With its escaping removed, the start of one reads:

```
PoseEstimation, poses=< "unknown, confidence=(double)0.798,
  keypoints=< "nose, confidence=(double)0.859, x=(double)0.252, y=(double)0.145, ...",
              "left.eye, confidence=(double)0.818, x=(double)0.315, y=(double)0.109, ...", ... >,
  connections=< ... > >,
  timestamp=(guint64)100000000, sequence-index=(uint)1, sequence-num-entries=(uint)3,
  parent-id=(int)256;
```

Three fields tie it to the rest. `timestamp` names the frame, `sequence-num-entries` says how many crops that frame had, and `parent-id` is the `id` of the box the crop came from. The keypoints are fractions of that box, not of the frame: x is 0 at the box's left edge and 1 at its right. `scripts/imsdk_pose.py` reads the record and maps the keypoints to the frame. On the first frame of a 720x480 test clip, the board's median keypoint landed 2.8 pixels from the CPU reference from Step 6, AI Hub's export of the same HRNet run on a computer (the worst 3.7). Over the whole clip the per-frame median is 4.1 pixels.

**Gotcha:** `qtimlmetaparser module=json` turns boxes into JSON, but for poses it writes only the timestamp. Parse the text.

**Gotcha:** Qualcomm's `hrnet_settings.json` drops every pose with a confidence under 51%. People lying on the floor often score lower, so `configs/hrnet_settings.json` sets 10% and the rules judge each keypoint's own score instead.

### The decision

`scripts/rules.py` holds the rules; it knows nothing about IMSDK and runs on any computer. Every person is tracked from frame to frame (`scripts/tracker.py`), and each measure is scaled by that person's standing height, so a person far from the camera counts the same as one close to it.

A **fall** has two parts:

1. **Going down fast from upright.** Either the hips drop by more than 0.35 of the person's standing height within 1.5 seconds, or the torso tips past 55 degrees within 3 seconds of being within 30 degrees of upright. The second catches falls straight away from a high camera, where the hips barely move in the image. Both need the person to have been upright in the last 3 seconds.
2. **Staying down for 2.5 seconds.** The person counts as down when their torso is tipped past 55 degrees, or their box is under 0.55 of their standing height, or their shoulders or hips have sunk well below where they were the last time the person stood upright. The last test matters for a corner camera: someone lying along the room's depth looks like an upright figure in the image.

Two exceptions keep everyday moves quiet. Someone whose legs stay straight and vertical under hips at standing height is on their feet, however far they bend, so a deep forward bend is not down. And someone who goes down with their hips inside the bed zone is lying down, not falling. A fall raises one `fall` event; `recovered` follows once the person has been upright for 2 seconds.

![A chart titled A fall stays down, bending over does not, with two columns side by side, each with hip drop, torso tilt and a strip for whether the person counts as down, over ten seconds. Behind the lines, the rule's state is a band over the full height of each plot: amber, labeled Checking, while it checks a fall, and red, labeled Fall alert, once it alerts. Left, Fall forward: alert 2.5 s after the drop. The hip drop crosses its 0.35 line at about 4 seconds, an amber Checking band starts there, the person counts as down from then on, and 2.5 seconds later the band turns red, Fall alert, to the end of the clip. Right, Picking something up: no alert. The torso tilt rises far past its 55 degree line, an amber Checking band runs for about 2.5 seconds, the down strip flickers on and off, and no red band follows](images/timeline.png)

The same person falling (left) and picking something up (right), from the board's keypoints. In the fall, the hips drop past their line at 4.2 seconds and start the check; the person counts as down from then on, and the alert fires 2.5 seconds later. Bending over tips the torso far past its line as well (to 143 degrees, against 175 in the fall) and starts a check too, but with the legs straight under the hips the person counts as down only in flickers, and 2.5 seconds after the tilt the app stops checking.

A **bed exit** has two levels, for a nurse who wants a warning before the alarm:

- `bed-edge`: someone who has been in the bed zone for 5 seconds (1 second for someone already in bed when the app starts, see below) sits up, with a foot or a knee clearly over the edge, for 1 second.
- `bed-exit`: the bed has been empty for 3 seconds, with or without a `bed-edge` warning first; the event's `warned` field says which. The bed is watched as a place, not a track, because a person who gets up often walks out of view. If they were last seen lying down, the app waits 15 seconds instead: a sleeper under a blanket can go unseen for a while.

A detector can miss someone lying under a blanket, so the bed looks empty until they sit up. YOLOX missed the sleeper in one stock clip for 15 seconds; RTMDet found him. As a safety net, a person who appears inside the bed zone with nobody in view just before counts as already in bed after 1 second.

The fall rules and the 2.5-second hold were tuned on the first five subjects of CAUCAFall and on GMDCSA-24; the CAUCAFall results below come from the other five.

### The privacy view

Python draws each frame of the view itself, on black, and the board encodes it to an MP4 file (`--view`): the skeletons, the bed zone, a status label and the time. Skeletons are drawn in two calm colors, the person's left side and right side; amber means the app is checking a possible fall, someone is at the edge of the bed, or the bed has just emptied, red means an alert, and the status reads All clear in green when nothing is going on. The camera image is never drawn into it, and the MQTT messages carry no images either. The view is drawn at most 540 lines tall and encoded on the board's video codec. On a 1080p video the pipeline ran at 50.4 FPS with the view on and 50.8 FPS without it, so drawing the view costs about 0.4 FPS, no more than the difference between two days' runs. That video has no bed zone, and the zone hid a trap: shading it again for every frame made drawing each frame take 26 ms, and held Step 5's clip to 29 FPS. The app now shades it once per color and reuses the result, and the same clip runs at about 53 FPS with the view or without it (with the CPU governor pinned; Step 5 below shows a run at the board's default). Showing it live on a screen or streaming it to a nurse station is the obvious next step; I have not built or tested that.

`scripts/render_view.py` draws the same view from a recorded run on any computer (with NumPy, `opencv-python-headless`, Pillow and ffmpeg), and with `--mode how` over the camera image.

**Gotcha:** `--output` writes the camera image to an MP4, through `qtivoverlay` (which drew no boxes on it in my runs). It is for checking the pipeline, it records the room, and it is off by default. Without it the camera image still goes through the encoder, whose output is dropped: a bare `fakesink` at the end of that path made the decoder hand out ordinary memory instead of hardware buffers, and `qtimlvconverter` then failed on every frame with "does not have FD memory".

## What you need

- A Dragonwing IQ-9075 EVK running Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device)
- SSH access to the board
- About 6 GB of free disk on the board, mostly the container image and Qualcomm's samples
- A computer with a browser and about 9 GB free for the test video: the [CAUCAFall dataset](https://data.mendeley.com/datasets/7w7fccy7ky/5) (CC BY 4.0, 8.3 GB as one zip). You copy one clip from it to the board.

## Step 1: run IMSDK on Ubuntu in Docker

This is the same setup as [the unattended-luggage guide](https://github.com/SamuelAlexander/dragonwing-unattended-luggage#step-1-run-imsdk-on-ubuntu-in-docker). If you followed it, run `sudo apt install ffmpeg unzip` and go to item 4. On the board:

1. Install Docker and the tools the steps use, and the MQTT broker for Step 4. Install the broker now: the container picks up its library when it starts.

   ```bash
   sudo apt update && sudo apt install docker.io qcom-fastrpc1 mosquitto mosquitto-clients git curl unzip ffmpeg
   ```

2. Add Qualcomm's device and environment files for the IQ-9075 ([Qualcomm's Docker page for image 2.1.0](https://imsdkdocs.qualcomm.com/archives/2.0.0/advanced/docker)). If curl gives up with error 22, the server is limiting downloads: wait a few minutes and run it again.

   ```bash
   sudo mkdir -p /etc/cdi /etc/docker/env
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
   ```

3. Pull the image (a 1 GB download, about 4 GB on disk) and Qualcomm's sample models, labels and video, which land in `~/Downloads/qimsdk_samples`:

   ```bash
   sudo docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:2.1.0
   curl -L -O https://raw.githubusercontent.com/qualcomm/sample-apps-for-qualcomm-linux/refs/heads/main/qualcomm-linux/scripts/download_artifacts_2.x.sh
   chmod +x download_artifacts_2.x.sh && ./download_artifacts_2.x.sh
   ```

   I tested with image `92fe270aeda4` (`sudo docker images` shows the ID), in case a later one behaves differently.

   **Gotcha:** run the download script as yourself, not with `sudo`. With `sudo` the files land in `/root/Downloads`, where nothing looks for them.

4. Clone this repository and start the container:

   ```bash
   git clone https://github.com/SamuelAlexander/dragonwing-fall-detection.git ~/fall-detection
   cd ~/fall-detection
   ./scripts/start_container.sh
   ```

   It ends with `started qimsdk-fall; enter with: ...`. The script runs Qualcomm's documented `docker run` as a container called `qimsdk-fall` and adds what this project needs: this folder at `/home/qimsdk/fall`, any USB webcam, the host's MQTT library, which the image lacks, and Pillow, which draws the privacy view's text.

## Step 2: get the models

HRNet came with Qualcomm's samples in Step 1. RTMDet comes from the public release of AI Hub's HRNetPose, which bundles it as the person detector (a 48 MB download):

```bash
./scripts/get_models.sh
```

You should see `person_detector.tflite` (RTMDet) and `pose_estimator.tflite` in `models/hrnet_pose_w8a8/`. The app uses RTMDet; the second file is AI Hub's own export of HRNet, which the CPU reference in Step 6 uses.

## Step 3: run the monitor on a video

CAUCAFall has ten people, each filmed doing five kinds of fall and five everyday activities in the same room, from a camera high in a corner. Its download page needs a browser: on your computer, open https://data.mendeley.com/datasets/7w7fccy7ky/5 and download the dataset, about 8.3 GB (mine arrived as `Dataset CAUCAFall.zip`). Unzip it there, and copy subject 6's forward fall (half a megabyte) to the board, replacing `<board>` with its address:

```bash
unzip -q -n "Dataset CAUCAFall.zip" -x "*.png" -d caucafall
ssh <board> mkdir -p fall-detection/media
scp "caucafall/Dataset CAUCAFall/CAUCAFall/Subject.6/Fall forward/FallForwardS6.avi" <board>:~/fall-detection/media/
```

On the board, convert it to H.264, which the board's decoder needs:

```bash
cd ~/fall-detection
./scripts/to_h264.sh media/caucafall media/FallForwardS6.avi
```

Then run the monitor on it, inside the container:

```bash
sudo docker exec qimsdk-fall python3 /home/qimsdk/fall/scripts/fall_app.py \
  --input /home/qimsdk/fall/media/caucafall/FallForwardS6.mp4 --aspect 1.5 \
  --csv /home/qimsdk/fall/out/s6.csv --events /home/qimsdk/fall/out/s6 \
  --view /home/qimsdk/fall/out/s6_privacy.mp4 2>&1 | grep -E '^EVENT|^frames'
```

`--aspect` is the video's width over its height (CAUCAFall is 720x480). The app prints each event as it happens and a summary at the end, among a lot of GStreamer warnings that the `grep` hides. On my board:

```
EVENT {"event": "fall", "track": 1, "t": 6.6, "trigger": "tilt", "since_drop_s": 2.65}
frames 202, people 201, poses 201, crops 989, 45.7 FPS end to end (4.4 s wall)
```

The evaluation run behind the clip at the top used a copy of the clip re-encoded on my computer, which gave the same alert at 6.65 s through the hip drop instead, with the person as track 2: two encoders give slightly different pixels, and this fall sits close to both triggers.

It leaves three files in `out/`: `s6.csv` with every person's box and 17 keypoints for every frame, `s6/events.jsonl` with every event, and `s6_privacy.mp4`, the privacy view. The first run of each model takes a few seconds longer while the NPU prepares its graph; the app keeps the prepared graph in `.qnn_cache/` for the next run.

**Gotcha:** the container runs as root, so `out/` and `.qnn_cache/` belong to root, and the board's shell can't write to them. Hand them back before the next step:

```bash
sudo docker exec qimsdk-fall chown -R $(id -u):$(id -g) /home/qimsdk/fall/out /home/qimsdk/fall/.qnn_cache
```

## Step 4: send events to the nurse station

MQTT passes messages between programs: a publisher sends to a named topic, and every subscriber to that topic gets a copy. Watch from a second shell on the board:

```bash
mosquitto_sub -h 127.0.0.1 -t 'fall/#' -v
```

and run Step 3's command again with `--mqtt 127.0.0.1 --topic fall/room-1`. Each frame's people go out on `fall/room-1/tracks`, and each event on `fall/room-1/events`:

```
fall/room-1/tracks {"t": 0.0, "people": [{"track": 1, "confidence": 0.715, "box": [0.3362, 0.0077, 0.1223, 0.3674]}]}
fall/room-1/events {"event": "fall", "track": 1, "t": 6.6, "trigger": "tilt", "since_drop_s": 2.65}
```

Python pushes each frame's people through an `appsrc` into IMSDK's `qtimsgpub`, and hands it each event with its `add-publish` signal. On Qualcomm's 102-second sample video, 3,056 frames, a subscriber received all 3,056 track messages.

The boxes could go out straight from the pipeline through `qtimlmetaparser`, but that needs a third branch off the detector's `tee` in front of `qtimetamux`, and in an earlier project on this SDK such a branch broke the crops after a few hundred frames.

Or let a script do both and count what arrived, from the board's shell (not the container):

```bash
./scripts/board/mqtt_test.sh media/caucafall/FallForwardS6.mp4 out/mqtt --aspect 1.5
```

It ends with `tracks messages: 202` and `event messages:  1`, one message for every frame of the clip and one for the fall.

Mosquitto listens only on the board itself by default; before a nurse station subscribes over the network, add a listener and authentication to its configuration.

## Step 5: watch a bed

The bed zone is a polygon in fractions of the frame's width and height, measured from the top-left corner, passed with `--bed`. CAUCAFall has no bed, so try it on a free stock clip of a man who sits up in bed, stands and walks out past the camera ([Pexels 4052924](https://www.pexels.com/video/man-waking-up-smiling-walking-away-from-bed-4052924/)). That camera sits at mattress height, so the outline runs along the top of the mattress, stepping down on the right where the wall and curtain show above it: `0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1`.

```bash
cd ~/fall-detection
mkdir -p media
curl -fL -o media/4052924.mp4 https://www.pexels.com/download/video/4052924/
./scripts/to_h264.sh media/stock media/4052924.mp4
sudo docker exec qimsdk-fall python3 /home/qimsdk/fall/scripts/fall_app.py \
  --input /home/qimsdk/fall/media/stock/4052924.mp4 --aspect 1.778 \
  --bed 0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1 --events /home/qimsdk/fall/out/bed \
  --view /home/qimsdk/fall/out/bed_privacy.mp4 2>&1 | grep -E '^EVENT|^frames'
```

On my board:

```
EVENT {"event": "bed-edge", "track": 2, "t": 4.96}
EVENT {"event": "bed-exit", "track": 9, "t": 26.2, "warned": true}
frames 697, people 816, poses 811, crops 3166, 49.2 FPS end to end (14.2 s wall)
```

He stands at about 23 seconds and is out of view soon after, so `bed-exit` came 3.2 seconds after he stood. The `bed-edge` warning came early, at 5 seconds, while he sat up and stretched. His legs run off the bottom of the frame, and in a replay of the same clip from another encode, HRNet put an ankle on his raised arm, well above the bed zone, which reads as a foot over the edge. The privacy view in `out/bed_privacy.mp4` shows the bed outline and both states.

For your own room, grab one frame of the camera's view with `ffmpeg -i my_room.mp4 -frames:v 1 frame.jpg`, read off the corners of the mattress in any image viewer, and divide by the frame's width and height. Draw it on a frame with the bed empty and give the outline one corner for every corner of the mattress you can see, following the perspective: a rectangle is right only when the camera is level with the bed. Trace the top of the mattress, not the bed frame below it, and keep the floor beside the bed out of the zone, because the edge warning needs a foot clearly outside the outline. Hips sit a little above the mattress, so let the edges against a wall or headboard run a few hundredths past it, where nobody can stand. I expect a camera beside the head or the foot of the bed to see legs swing over the side better than one facing the bed's long side, but I have not tested that.

## Step 6 (optional): test the rules on your computer

Every board run in this guide saved its keypoints as CSV in `results/`, so the rules can be changed and re-scored without the board. On any computer with Python 3:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-fall-detection.git
cd dragonwing-fall-detection
python3 -m venv .venv && source .venv/bin/activate   # on Ubuntu, first: sudo apt install python3-venv
pip install numpy
python3 scripts/eval_clips.py test-data/caucafall/labels_eval.csv results/board/caucafall_v3
```

That re-scores the 50 held-out CAUCAFall clips in a few seconds, prints one line per clip and ends with the totals behind the results below: `{"ok": 45, "ok + extra": 0, "pending at clip end": 2, "missed": 1, "false alert": 2, "alerted without zone": 0, "no alert": 0, "no pose file": 0}`. With `labels_dev.csv` the same command scores the first five people, and `results/second-set/README.md` has the commands for GMDCSA-24 and the stock clips. `scripts/run_rules.py` replays one CSV and prints its events. To make keypoints from your own footage on a computer, `scripts/pose_ref.py` runs RTMDet and AI Hub's export of HRNet on the CPU and writes the same CSV. It needs the models from Step 2 (`get_models.sh` needs bash, curl and unzip):

```bash
pip install opencv-python-headless ai-edge-litert
./scripts/get_models.sh
python3 scripts/pose_ref.py my_room.mp4 my_room.csv
```

Its median keypoint came 2.8 pixels from the board's on the first frame I compared (4.1 over the whole clip), but its crops are padded around each box, as HRNet was trained, and the board's are not, so borderline falls can come out differently. `./verify` runs the unit tests.

## Results

### Speed

| What | Measured on the board |
|---|---|
| RTMDet on the NPU, inference only | 12.2 ms per frame |
| HRNet (Qualcomm's sample) on the NPU, inference only | 2.1 ms per crop |
| The same two models on the CPU, 8 threads, inference only | 87.7 ms and 21.5 ms |
| The whole app on a 1080p video, privacy view and debug video on, end to end | 50.4 FPS |
| RTMDet and AI Hub's HRNet on the CPU, 8 threads, first 300 frames of the same video (person crops only, OpenCV decode, no rules or view) | 10.5 FPS |

The CPU governor was pinned to `performance` for every run in this table and for the frame rates under The privacy view, and the NPU ran at the delegate's default clock. The inference-only numbers come from the board's own QNN delegate (QAIRT 2.46, as in the rest of this series); the app ran in the container, which brings QAIRT 2.50. With the delegate's performance mode (`htp_performance_mode=1`) RTMDet takes 7.9 ms and HRNet 1.3 ms. IMSDK's notes warn that daisy-chained pose models run slowly; two models in a chain held 50 FPS at 1080p here, with 4.6 crops a frame, so a 30 FPS camera has room to spare. That beats the two inference times added up (12.2 + 4.6 x 2.1 ms, about 46 FPS) because a `queue` between the models gives each its own thread, so RTMDet works on the next frame while HRNet works on this one; HRNet also gets each frame's crops as one batch, and the container brings a newer QAIRT. I did not measure which of these counts most. The CPU baseline flatters the CPU: in those 300 frames the board found a person in only 29, so HRNet ran about once every ten frames, against 4.6 crops a frame on the NPU. RTMDet alone, at 87.7 ms, holds the CPU under 11.4 FPS before any pose runs. `results/bench/README.md` says how each number was measured.

### Falls, on people the rules never saw

The fall rules were tuned on CAUCAFall's first five people and on GMDCSA-24 (below), and frozen before the evaluation on CAUCAFall's other five. Two things to know about that split. I had already run one of the held-out clips, the forward fall at the top, on the board to test the pipeline, though not to tune the rules. And after the freeze I changed the bed rules and fixed a second alert for the same fall. Neither change alters the result of any CAUCAFall clip.

| CAUCAFall, people 6 to 10 | Result |
|---|---|
| Falls that raised an alert | 22 of 25 |
| Falls still on the floor when the clip ended, no alert yet | 2 of 25 |
| Falls missed | 1 of 25 |
| Alert time after the fall starts (median) | 2.5 s, from 1.8 to 6.8 s |
| Everyday activities with a false alert | 2 of 25, both kneeling |

Alert times count from the first frame the dataset labels as a fall. Those labels often start partway down, after the hips have begun to drop, which is how an alert can come less than 2.5 seconds after it.

The two false alerts are people kneeling and bending forward for a few seconds, which to a camera looks a lot like someone who fell to their knees and stayed there. On the first five people, 17 of 25 falls alerted, 2 were cut off by the end of the clip and 6 were missed, with no false alerts. In the ones I looked at, those misses were falls that end lying along the camera's line of sight: from a high corner, a person lying toward or away from the camera looks like a short upright figure. The sunk-shoulder test above catches some of these; the rest look upright to a single corner camera.

![Three frames from the held-out CAUCAFall clips with skeletons over the camera image and two meters for hip drop and torso tilt. Left, titled Caught, fall to the side: a red skeleton lying across the floor, torso tilt 88 degrees. Middle, titled Missed, fall forward: a person lying on the floor toward the camera with a skeleton in the calm colors of no alert, torso tilt 168 degrees. Right, titled False alert, kneeling: a red skeleton of a person kneeling and bent forward, torso tilt 103 degrees](images/caught-missed-false.jpg)

Left, a fall to the side: the torso lies at 88 degrees and the alert is up. Middle, the one held-out fall the app missed, for a different reason. The detector lost her for about a second mid-fall, and she came back on the floor 0.66 body heights from where she was last seen, just past the 0.6 limit for taking over the old track. The new track had never been seen upright, and a fall must start from upright, so her skeleton stays in the calm colors of no alert. Right, one of the two false alerts: kneeling and leaning forward tipped the torso past 55 degrees and kept the person down for 2.5 seconds.

### Falls in other rooms, and bed exits

GMDCSA-24 (credits at the end) films four people with a single webcam, in rooms and from angles unlike CAUCAFall's corner camera. Its clips are short, often stopping a second or two after the fall, so many falls end before the 2.5-second hold does:

| GMDCSA-24, on the board | Result |
|---|---|
| Falls to the floor that raised an alert inside the clip | 49 of 68 |
| Falls still on the floor when the clip ended | 17 of 68 |
| Falls missed | 2 of 68, both from a bed to the floor |
| Alert time after the fall starts (median) | 3.2 s, from 2.1 to 4.1 s |
| Everyday activities with a false alert (lying down on a bed is scored under What it cannot tell apart) | 3 of 71 |

The false alerts were one person lying down to sleep on the floor, one walking in and straight into push-ups, and one sitting on a bed, which no bed zone covered. These clips shaped one of the rules (the on-their-feet exception, from a yoga forward bend), so they are not unseen data the way CAUCAFall's last five people are.

No public dataset films a bed exit from a care-room camera, so bed exits are the weakest-tested part of this guide. Of 31 free stock clips I checked, 2 show someone getting out of bed from a still camera. In the one that runs long enough, the app raised `bed-exit` 3.2 seconds after the man stood up. In the other, the clip ends 2 seconds after she walks out of the frame, 1 second short of the alert; the `bed-edge` warning had fired while she sat on the edge. The one clip of someone sitting up onto the edge without leaving, filmed facing the bed's long side, raised no `bed-edge`: his knees stay over the mattress in the image and his feet are below the frame. Five clips of everyday moves (getting into bed, yoga, push-ups, picking up a mat) raised nothing. `results/second-set/README.md` has each clip.

![Four frames of a man, his face blurred, getting out of bed, with the bed zone shaded along the top of the mattress: 1, sitting up in bed, the zone in aqua, All clear; 2, standing in front of the camera with his hips above the zone, which turns amber as the Bed empty clock starts; 3, still out of the zone, the clock running; 4, the empty bed, the zone red under a solid red Bed exit chip](images/bed-exit.jpg)

The clip that alerts, with the bed zone drawn along the top of the mattress; this camera sits at mattress height, not high in a corner. Once his hips rise above the zone, the bed counts as empty, and 3 seconds later, with him out of view, the app raises `bed-exit`.

### What it cannot tell apart

- **Lying down on the floor on purpose** looks like a fall: going down fast and staying down is the definition. In GMDCSA-24, one person lying down to sleep on the floor and one dropping into push-ups raised alerts.
- **Kneeling and bending forward** for a few seconds raised both of CAUCAFall's false alerts.
- **Falls along the camera's line of sight** can look like an upright figure; see above.
- **A fall onto the bed** is meant to raise nothing when a bed zone is set: going down onto the bed is lying down. GMDCSA-24 counts 11 such clips as falls; I have not scored them with a zone, because each needs its own bed outline. Without `--bed`, 6 of those 11 alerted, and so did 7 of its 10 everyday clips on a bed, every one of them someone lying down: set the zone.
- **Under a blanket** a detector can miss the sleeper (YOLOX did in one clip; RTMDet did not), and then a bed exit is only caught once the person sits up.

## Project structure

```
dragonwing-fall-detection/
├── scripts/
│   ├── fall_app.py          the app: the IMSDK pipeline, the join, events, MQTT, the privacy view
│   ├── rules.py             the decision: falls and bed exits
│   ├── keypoints.py         a person's 17 keypoints and the measures the rules use
│   ├── tracker.py           follows each person from frame to frame
│   ├── imsdk_pose.py        reads IMSDK's pose records
│   ├── imsdk_meta.py        reads IMSDK's detection records
│   ├── analytics.py         zones and dwell timers, from the luggage guide
│   ├── render_view.py       the privacy view, live or from a recorded run
│   ├── explainers.py        this guide's pictures, from the board's keypoints
│   ├── pose_ref.py          the same two models on a computer's CPU
│   ├── eval_clips.py        scores runs against labeled clips
│   ├── run_rules.py         replays a recorded run
│   ├── bench.py             per-model latency
│   ├── start_container.sh   starts the IMSDK container for this project
│   ├── get_models.sh        downloads RTMDet
│   ├── to_h264.sh           converts videos for the board's decoder
│   ├── *_labels.py, get_stock.py   build the test labels and fetch the stock clips
│   ├── brand_tokens.py      the privacy view's colors
│   ├── tests/               unit tests, with pose records recorded on the board
│   └── board/               batch runs, the MQTT test and a raw metadata dump
├── configs/                 HRNet's post-processing settings, with a lower confidence floor
├── test-data/               where the test videos come from, and their labels
├── results/                 the board runs behind this guide's numbers
├── images/                  this guide's images and the diagram's source
├── assets/fonts/            Montserrat, for the privacy view
├── verify                   runs the unit tests, no board needed
└── LICENSE                  Apache-2.0
```

## Troubleshooting

**No poses, or skeletons only while people stand.** HRNet's post-processing drops poses under its confidence floor. The app uses `configs/hrnet_settings.json` (10%); Qualcomm's own file says 51%.

**People vanish from the CSV after they fall.** That was ByteTrack (`qtiobjtracker`), which only starts tracks from confident boxes, and people lying on the floor score low. The app tracks in Python instead. If you add the tracker back, expect falls to be missed.

**`qtimsgpub` aborts in `gst_mosquitto_handler_init`.** The image has no `libmosquitto.so.1`. Install `mosquitto` on the board as in Step 1, then run `./scripts/start_container.sh` again, which mounts the board's copy.

**`Permission denied` writing to `out/` from the board's shell.** The container runs as root; see the Gotcha in Step 3.

**A wall of `<E>` lines about `GatherNd` the first time the app runs.** RTMDet has one operation the NPU can't run, so the delegate leaves it to the CPU. The lines are noise, and once `.qnn_cache/` holds the prepared graph they stop.

## Going further

- **Go live with a camera.** The app reads files. IMSDK's `v4l2src` webcam chain from the luggage guide's Step 5 should replace the `filesrc ! qtdemux ! h264parse ! v4l2h264dec` part of the pipeline; I have not tested it, so watch for the hardware-memory trap described under The privacy view.
- **Film your own room.** Every number here comes from datasets. A short session in your own room, with soft landings on a mat, tells you how the rules behave at your camera's angle.
- **Learn the decision.** The rules are hand-written. A small classifier over the keypoint sequences, trained on falls and everyday moves, is the next step when rules run out.
- **Two cameras.** Someone lying along one camera's line of sight is clear to a second camera at right angles to it.

## Credits

- **CAUCAFall**: J. C. Eraso et al., Universidad del Cauca, "Dataset for human fall recognition in an uncontrolled environment", [Data in Brief, 2022](https://www.sciencedirect.com/science/article/pii/S2352340922008162); data on [Mendeley Data](https://data.mendeley.com/datasets/7w7fccy7ky/5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its frames appear here cropped or resized, with overlays added.
- **GMDCSA-24**: E. Alam et al., "GMDCSA24: A Dataset for Human Fall Detection in Videos", Data in Brief, 2024, [Zenodo](https://zenodo.org/records/13354453), CC BY 4.0. Used for testing; no frames shown.
- **Stock clips**: [Pexels](https://www.pexels.com/license/), listed with their links in `test-data/stock/clips.csv`. The bed-exit frames are from clip 4052924, with the man's face blurred.
- **IQ-9075 EVK photo** in the diagram: Qualcomm's [product image](https://www.qualcomm.com/developer/hardware/qualcomm-iq-9075-evaluation-kit-evk).
- **RTMDet-m and HRNet** w8a8: [Qualcomm AI Hub Models](https://huggingface.co/qualcomm/HRNetPose) (RTMDet from [MMDetection](https://github.com/open-mmlab/mmdetection), Apache-2.0; HRNet, MIT); HRNet and the sample video also from Qualcomm's IMSDK samples.
- **Montserrat**: Julieta Ulanovsky and contributors, SIL Open Font License (`assets/fonts/OFL.txt`).

## License

The code is Apache-2.0 (`LICENSE`). The datasets, models and font keep their own licenses, listed above.
