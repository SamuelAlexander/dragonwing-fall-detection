# MQTT events and the live privacy view (criterion 4), 2026-12-09

Superseded for MQTT by `../readme_runs/` and `../mqtt_long/`: this run published the boxes with
`qtimlmetaparser` from a third detector branch, which the app no longer does. The privacy-view
evidence below still holds.

IQ-9075, QIM SDK 2.1 container, Mosquitto 2.0.18 on the board's host. CAUCAFall subject 6
"Fall forward".

```
# on the board's host
scripts/board/mqtt_test.sh media/caucafall/S06_Fallforward.mp4 results/board/mqtt --aspect 1.5
```

- `mosquitto_sub.log`: everything a subscriber to `fall/#` received. 202 messages on
  `fall/room-1/tracks` (one per frame: boxes as JSON from `qtimlmetaparser`, no images) and one
  on `fall/room-1/events`: `{"event": "fall", "track": 2, "t": 6.65, "trigger": "drop",
  "since_drop_s": 2.5}`.
- `privacy_view.mp4`: the view the app encoded on the board while it ran (720x480, 20 FPS,
  202 frames), skeletons on black; `privacy_view_frames.jpg` shows 3.0 s, 5.5 s and 7.5 s
  (all clear, checking, fall).
- `fall_app.log`: 46.9 FPS end to end for this clip with MQTT and the view on (smoke grade).
