# README steps run verbatim, and the long MQTT test (2026-12-09, last board slot)

`scripts/board/slot_runs.sh` on the board's host, fresh `qimsdk-fall` container, final code.
`step4.log` and `metamux.log` (second slot) were copied from the terminal, where `tee` printed
them, after the board was unlocked; the files on the board have the same lines.

- `steps_2026-12-24.log`: README Steps 3, 4, 5 and 6 as written, on the final code, from a fresh copy
  of the repository in `~/fall-detection` with the models from `get_models.sh`. CPU governor on its
  default (`schedutil`), as a reader's board has it. The same events, frame and crop counts as the
  2026-12-09 and 2026-12-10 runs below; 45.7 and 49.2 FPS. The README quotes this run. The two
  source clips were already on the board; Steps 1.1 to 1.3 (Docker, the image, the samples) were
  not repeated.
- `step3.log`: README Step 3 as written (FallForwardS6.avi converted on the board with
  `to_h264.sh`, no `--output`): fall at 6.6 s via the tilt trigger, 47.3 FPS end to end. The
  first attempt, with a bare `fakesink` ending the camera path, failed on every frame ("does
  not have FD memory"); ending in `v4l2h264enc ! fakesink` fixed it (`scripts/fall_app.py`).
- `step5.log`, `step5_events.jsonl`: README Step 5 as written, re-run 2026-12-10 with the
  mattress outline from the geometry review (Pexels 4052924): `bed-edge` at 4.96 s,
  `bed-exit` at 26.2 s (`warned: true`), 47.3 FPS. With the earlier lower-half zone,
  2026-12-09: the same `bed-edge`, `bed-exit` at 26.28 s, 47.9 FPS.
- `mqtt_long.log` with `../mqtt_long/`: `scripts/board/mqtt_test.sh` on Qualcomm's sample
  `video.mp4` (3,056 frames, 1080p) with the per-frame JSON published from Python: 3,056 track
  messages received; 2,604 poses, the same as the run without MQTT (`../../bench/`), so the
  crops held to the end. No person is detected from frame 2,500 on, hence no poses there.
- `step4.log`: README Step 4 as written, after Step 3 left `out/` owned by root: 202 track
  messages, 1 event (the same fall as Step 3).
- `metamux.log`: `scripts/board/metamux_appsrc_test.py`: YOLOX's text pushed back unchanged
  through an appsrc into qtimetamux (parse_launch, linked with `link_pads`): 202 pose buffers,
  0 from a crop. qtivoverlay drew the pushed boxes for the first 3 s of the clip and nothing
  after (pure-green overlay pixels at 0.5, 1.5, 3, 4.5, 6, 7.5, 9 s: 2286, 4673, 2506, 0, 0,
  0, 0). An earlier single-frame check reported "no boxes"; that was wrong.
- Re-run later (third slot) as luggage suggested; the script already copies each frame's PTS
  and duration onto the pushed buffer, with the appsrc `is-live=false block=true`. Plain and
  with `qtiobjtracker` in front of the appsink (as the luggage app has it): 0 crops from 202
  pose buffers both times. Overlay green pixels at the same seven times: plain 0, 4675, 0, 0,
  0, 0, 0; with the tracker 0, 0, 0, 0, 0, 0, 5268. The overlay draws the pushed boxes only now
  and then, not for a fixed stretch; the "first 3 s" above was one run's pattern.
- For comparison, `fall_app.py --output` (boxes straight from qtimlpostprocess into
  qtimetamux, crops working all through): qtivoverlay drew nothing at any of those times.
