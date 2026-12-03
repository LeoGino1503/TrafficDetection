#include <gst/gst.h>
#include "gst-nvdscustomevent.h"


int send_roi_update(
    GstPad *src_pad,
    const char *stream_id,
    unsigned int roi_count,
    const unsigned int *rectangles
)
{
    if (!src_pad || !stream_id ||
        !rectangles || roi_count == 0) {
        return 0;
    }

    RoiDimension *rois = g_new0(
        RoiDimension,
        roi_count
    );

    for (unsigned int i = 0; i < roi_count; i++) {

        rois[i].left = rectangles[i * 4];
        rois[i].top = rectangles[i * 4 + 1];
        rois[i].width = rectangles[i * 4 + 2];
        rois[i].height = rectangles[i * 4 + 3];
    }

    GstEvent *event = gst_nvevent_new_roi_update(
        (gchar *)stream_id,
        roi_count,
        rois
    );

    g_free(rois);

    if (!event) {
        return 0;
    }

    return gst_pad_push_event(src_pad, event);
}
