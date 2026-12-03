import ctypes

from pathlib import Path


class DynamicROIUpdater:

    LIB_PATH = Path(
        "/app/libs/libroi_event_bridge.so"
    )

    def __init__(self, pipeline):

        self.pipeline = pipeline

        self.lib = ctypes.CDLL(
            str(self.LIB_PATH)
        )

        self.lib.send_roi_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_uint)
        ]

        self.lib.send_roi_update.restype = (
            ctypes.c_int
        )

    def update(
        self,
        rectangles,
        source_id=0
    ):

        if not rectangles:
            raise ValueError("No ROI rectangles")

        preprocess = self.pipeline.get_by_name(
            "roi-preprocess"
        )

        if preprocess is None:
            raise RuntimeError(
                "nvdspreprocess not found"
            )

        sink_pad = preprocess.get_static_pad(
            "sink"
        )

        src_pad = sink_pad.get_peer()

        if src_pad is None:
            raise RuntimeError(
                "Preprocess sink pad is not linked"
            )

        values = []

        for left, top, width, height in rectangles:

            if min(left, top) < 0:
                raise ValueError("Invalid ROI position")

            if width <= 0 or height <= 0:
                raise ValueError("Invalid ROI size")

            values.extend([
                int(left),
                int(top),
                int(width),
                int(height)
            ])

        roi_array = (
            ctypes.c_uint * len(values)
        )(*values)

        print(
            f"[ROI EVENT] Source={source_id}",
            flush=True
        )

        print(
            f"[ROI EVENT] Rectangles={rectangles}",
            flush=True
        )

        result = self.lib.send_roi_update(
            ctypes.c_void_p(hash(src_pad)),
            str(source_id).encode("utf-8"),
            len(rectangles),
            roi_array
        )

        if result != 1:
            raise RuntimeError(
                "ROI update event rejected"
            )

        print(
            "[ROI EVENT] Event delivered successfully",
            flush=True
        )

        return True

