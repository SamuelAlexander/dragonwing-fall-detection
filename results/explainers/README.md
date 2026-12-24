# Explainer pictures

Every picture in the README that draws on the camera image was made on a computer from the
board's keypoints (`results/board/...`), with the rules re-run by `scripts/explainers.py`,
the same way `scripts/eval_clips.py` scores them. The videos are the H.264 copies made with
`scripts/to_h264.sh`, as run on the board: CAUCAFall in `~/Datasets/caucafall/h264/`, the
Pexels clip in `~/Datasets/fall-stock/h264/`. Run from the repository root, with the
project's `.venv` (NumPy, OpenCV, Pillow, Matplotlib).

`images/hero.gif` and `pipeline-s06.mp4`, CAUCAFall subject 6, fall forward:

    V=~/Datasets/caucafall/h264; R=results/board/caucafall_v3
    .venv/bin/python scripts/explainers.py pipeline $V/S06_Fallforward.mp4 \
        $R/S06_Fallforward.csv results/explainers/pipeline-s06.mp4 --hold 2
    .venv/bin/python scripts/hero_gif.py results/explainers/pipeline-s06.mp4 images/hero.gif

`hero_gif.py` takes 10 frames a second from 2 s on at 720 px wide and overlays the corner
mark (the corner bug, bottom right, on the privacy panel's ink, written by
`brand_tokens.paste_bug` on a 720x540 transparent frame). Its 256-color palette is ffmpeg's
`palettegen` (stats_mode=full) plus the brand's footage and state colors added exactly, with
no dithering, so the Fall chip stays flat #B21820 and All clear stays green.

`images/timeline.png`, the fall and subject 6 picking something up:

    .venv/bin/python scripts/explainers.py timeline images/timeline.png \
        --plot results/explainers/timeline-plot.png \
        "Fall forward" $V/S06_Fallforward.mp4 $R/S06_Fallforward.csv 1.5 \
        "Picking something up" $V/S06_Pickupobject.mp4 $R/S06_Pickupobject.csv 1.5

The rule's state is drawn as bands behind the lines (brand round 5, the studio's
`brand/charts.py`: `chart` and `bands`): amber Checking while the rule checks a fall, red Fall
alert once it alerts. Each column's title gets the app's own time from the drop to the alert.

`images/caught-missed-false.jpg`, three held-out clips (subject 7 at 6.9 s, subject 9 at
5.5 s, subject 10 at 4.7 s), joined with ffmpeg:

    E=/tmp/grabs; mkdir -p $E
    .venv/bin/python scripts/explainers.py grab $V/S07_Fallleft.mp4 $R/S07_Fallleft.csv 6.9 \
        $E/a.jpg --title "Caught: fall to the side"
    .venv/bin/python scripts/explainers.py grab $V/S09_Fallforward.mp4 $R/S09_Fallforward.csv 5.5 \
        $E/b.jpg --title "Missed: fall forward"
    .venv/bin/python scripts/explainers.py grab $V/S10_Kneel.mp4 $R/S10_Kneel.csv 4.7 \
        $E/c.jpg --title "False alert: kneeling"
    ffmpeg -i $E/a.jpg -i $E/b.jpg -i $E/c.jpg -filter_complex "[0]pad=iw+12:ih:0:0:color=0x0D1715[a];\
    [1]pad=iw+12:ih:0:0:color=0x0D1715[b];[a][b][2]hstack=inputs=3,scale=1800:-1" -q:v 3 \
        images/caught-missed-false.jpg
    .venv/bin/python scripts/brand_stamp.py images/caught-missed-false.jpg

`images/bed-exit.jpg`, Pexels 4052924:

    .venv/bin/python scripts/explainers.py strip images/bed-exit.jpg \
        ~/Datasets/fall-stock/h264/4052924.mp4 results/board/stock/4052924.csv 5 23.4 24.5 26.4 \
        --captions "Sitting up in bed" "Hips leave the bed zone" "Still out: the clock runs" \
        "Out for 3 s: bed exit" --aspect 1.778 --bed 0,0.5,0.42,0.5,0.6,0.6,1,0.58,1,1,0,1 --height 450 --cols 2 \
        --blur-faces

His face is blurred here and in the video (`FaceBlur` in `scripts/explainers.py`, placed by HRNet's
own face keypoints): the Pexels license rules out showing recognizable people in a bad light, and
this guide is about care rooms.

The `timeline` and `strip` commands draw their backgrounds and charts with a design library that is
not in this repository, so they stop without it.
`scripts/render_video.py`, `scripts/media_films.py` and `scripts/brand_photos.py` need it too.

## What the traces showed (2026-12-10)

- S09 fall forward, the held-out miss: no detection from 2.10 s to 3.15 s; the hips came
  back 0.66 body heights from where they were last seen (as `_track` measures it,
  `trace.log`), past `_track`'s 0.6 limit for inheriting a track. The new track was
  never upright, so no fall could start.
- S10 kneel, false alert: `fall` at 4.65 s, trigger `tilt`, down for 2.75 s.
- Pexels 4052924, with the mattress outline from the 2026-12-10 geometry review: the bed
  counts as empty from 23.16 s (hips above the zone's top edge); `bed-exit` at 26.16 s
  (`trace.log`). With the earlier lower-half zone: 23.28 s and 26.28 s.
- S06 fall forward (the clip at the top and the chart): the hip drop passes 0.35 at 4.15 s,
  which starts the check; `fall` at 6.65 s, trigger `drop`.
- The frame grabs' torso tilt, as drawn: S07 fall left at 6.9 s, 88 degrees; S09 fall forward
  at 5.5 s, 168 degrees; S10 kneel at 4.7 s, 103 degrees.

`trace.log` recomputes these numbers from the board CSVs (`.venv/bin/python
scripts/trace_numbers.py > results/explainers/trace.log`); the README cites it, not this note.
