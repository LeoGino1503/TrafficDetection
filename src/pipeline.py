from gi.repository import Gst

from src.deepstream.probes.tracker_probe import tracker_probe
pgie = Gst.ElementFactory.make(
    "nvinfer",
    "primary-inference"
)

tracker = Gst.ElementFactory.make(
    "nvtracker",
    "tracker"
)

osd = Gst.ElementFactory.make(
    "nvdsosd",
    "onscreendisplay"
)
pipeline.add(pgie)
pipeline.add(tracker)
pipeline.add(osd)
pgie.link(tracker)
tracker.link(osd)
tracker_src_pad = tracker.get_static_pad("src")
if tracker_src_pad is None:
    raise RuntimeError("Cannot get NvDCF source pad")
tracker_src_pad.add_probe(
    Gst.PadProbeType.BUFFER,
    tracker_probe,
    None
)
