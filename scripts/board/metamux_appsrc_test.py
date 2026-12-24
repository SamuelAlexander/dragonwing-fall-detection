#!/usr/bin/env python3
"""Does text pushed into qtimetamux from Python become crops and overlay boxes?

In fall_app.py's first version (built with the qimsdk Pipeline builder), detections passed
through Python into qtimetamux gave no crops and no overlay boxes, while the luggage app
drew boxes that way in November. This settles it with Gst.parse_launch: YOLOX's text goes
to an appsink, Python pushes the same bytes unchanged into an appsrc linked to
qtimetamux's data pad, and the result feeds (a) qtimlvconverter roi crops into HRNet and
(b) qtivoverlay into an MP4. Prints how many pose buffers came from a real crop
(parent-id >= 0); look at the MP4 for boxes.

    python3 scripts/board/metamux_appsrc_test.py IN.mp4 OUT.mp4   (inside the container)
"""
import os
import sys

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

S = "/home/qimsdk/Downloads/qimsdk_samples"
QNN = ('delegate=external external-delegate-path=libQnnTFLiteDelegate.so '
       'external-delegate-options="QNNExternalDelegate,backend_type=htp;"')
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import imsdk_pose  # noqa: E402


def main():
    src, out = sys.argv[1], sys.argv[2]
    # --tracker: put qtiobjtracker in front of the appsink, as the luggage app has it
    TRACK = "! qtiobjtracker algo=bytetrack " if "--tracker" in sys.argv else ""
    Gst.init(None)
    pipe = Gst.parse_launch(f"""
filesrc location={src} ! qtdemux ! queue ! h264parse ! v4l2h264dec capture-io-mode=4 output-io-mode=4
 ! video/x-raw,format=NV12 ! queue ! tee name=t0
t0. ! queue ! mux.
t0. ! queue ! qtimlvconverter ! queue ! qtimltflite model={S}/models/yolox_quantized.tflite {QNN}
 ! queue ! qtimlpostprocess module=yolov8 results=10 labels={S}/labels/yolox.json
   settings="{{\\"confidence\\": 40.0}}" ! text/x-raw {TRACK}! queue
 ! appsink name=det emit-signals=true sync=false async=false max-buffers=0
appsrc name=back is-live=false format=time block=true stream-type=0 caps=text/x-raw,format=utf8
qtimetamux name=mux ! queue ! tee name=t1
t1. ! queue ! qtimlvconverter mode=roi-batch-cumulative image-disposition=centre ! queue
 ! qtimltflite model={S}/models/hrnet_pose_quantized.tflite {QNN} ! queue
 ! qtimlpostprocess module=hrnet results=1 labels={S}/labels/hrnet_pose.json
   settings={ROOT}/configs/hrnet_settings.json ! text/x-raw ! queue
 ! appsink name=pose emit-signals=true sync=false async=false max-buffers=0
t1. ! queue ! qtivoverlay ! queue ! v4l2h264enc capture-io-mode=4 output-io-mode=5 ! h264parse
 ! mp4mux ! filesink location={out} async=false
""")
    back = pipe.get_by_name("back")
    # parse_launch cannot link an appsrc to qtimetamux's request pad; link it by hand.
    if not back.link_pads("src", pipe.get_by_name("mux"), "data_%u"):
        raise SystemExit("could not link the appsrc to qtimetamux")
    counts = dict(det=0, pose=0, cropped=0)

    def on_det(sink):
        buf = sink.emit("pull-sample").get_buffer()
        data = buf.extract_dup(0, buf.get_size())
        counts["det"] += 1
        out = Gst.Buffer.new_wrapped(data)          # the same bytes, unchanged
        out.pts, out.duration = buf.pts, buf.duration
        back.emit("push-buffer", out)
        return Gst.FlowReturn.OK

    def on_pose(sink):
        buf = sink.emit("pull-sample").get_buffer()
        e = imsdk_pose.parse(buf.extract_dup(0, buf.get_size()))
        counts["pose"] += 1
        if e is not None and e.parent_id >= 0:
            counts["cropped"] += 1
        return Gst.FlowReturn.OK

    pipe.get_by_name("det").connect("new-sample", on_det)
    pipe.get_by_name("det").connect("eos", lambda *_: back.emit("end-of-stream"))
    pipe.get_by_name("pose").connect("new-sample", on_pose)
    loop = GLib.MainLoop()
    bus = pipe.get_bus()
    bus.add_signal_watch()
    bus.connect("message::eos", lambda *_: loop.quit())
    bus.connect("message::error", lambda _b, m: (print("ERROR", m.parse_error()[0].message), loop.quit()))
    pipe.set_state(Gst.State.PLAYING)
    loop.run()
    pipe.set_state(Gst.State.NULL)
    print(f"detection buffers {counts['det']}, pose buffers {counts['pose']}, "
          f"from a real crop {counts['cropped']}")


if __name__ == "__main__":
    main()
