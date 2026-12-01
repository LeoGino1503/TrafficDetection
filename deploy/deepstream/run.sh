#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

unset USE_NEW_NVSTREAMMUX
# Decode on the CPU so codec support does not depend on NVDEC.
export GST_PLUGIN_FEATURE_RANK=nvv4l2decoder:NONE,nvh264dec:NONE,nvh265dec:NONE

case "$DEEPSTREAM_SOURCE" in
    mp4)
        [[ -f "$DEEPSTREAM_INPUT" && -r "$DEEPSTREAM_INPUT" ]] ||
            fail "Cannot read input MP4: $DEEPSTREAM_INPUT"
        source=(filesrc "location=$DEEPSTREAM_INPUT" '!' decodebin)
        live_source=false
        ;;
    rtsp)
        [[ "$RTSP_URL" == rtsp://* || "$RTSP_URL" == rtsps://* ]] ||
            fail "Set RTSP_URL to a camera URL"
        [[ "$RTSP_TRANSPORT" == tcp || "$RTSP_TRANSPORT" == udp ]] ||
            fail "RTSP_TRANSPORT must be tcp or udp"
        source=(rtspsrc "location=$RTSP_URL" "protocols=$RTSP_TRANSPORT"
            '!' 'application/x-rtp,media=video' '!' decodebin)
        live_source=true
        ;;
    *)
        fail "DEEPSTREAM_SOURCE must be mp4 or rtsp"
        ;;
esac

if [[ ! -r /engines/yolo26n_fp32_opset17_1070ti.engine &&
      ! -r /models/yolo26-opset17/yolo26n.onnx ]]; then
    fail "Provide the YOLO26 TensorRT engine or the YOLO26 ONNX model listed in /app/infer.txt"
fi

if [[ -n "$DEEPSTREAM_OUTPUT" ]]; then
    [[ ! -e "$DEEPSTREAM_OUTPUT" && ! -L "$DEEPSTREAM_OUTPUT" ]] ||
        fail "Output already exists: $DEEPSTREAM_OUTPUT"
    [[ -w "$(dirname -- "$DEEPSTREAM_OUTPUT")" ]] ||
        fail "Output directory is not writable: $(dirname -- "$DEEPSTREAM_OUTPUT")"
    sink=(nvvideoconvert '!' 'video/x-raw,format=I420' '!'
        x264enc speed-preset=veryfast tune=zerolatency '!' h264parse '!' mp4mux '!'
        filesink "location=$DEEPSTREAM_OUTPUT" sync=false)
else
    sink=(fakesink sync=false)
fi

exec gst-launch-1.0 -e \
    nvstreammux name=mux batch-size=1 width=1280 height=960 enable-padding=true \
        "live-source=$live_source" \
        batched-push-timeout=40000 '!' \
    nvinfer config-file-path=/app/infer.txt '!' \
    nvvideoconvert '!' 'video/x-raw(memory:NVMM),format=RGBA' '!' \
    nvdsosd process-mode=0 '!' "${sink[@]}" \
    "${source[@]}" '!' 'video/x-raw' '!' queue '!' videoconvert '!' \
    'video/x-raw,format=NV12' '!' nvvideoconvert '!' \
    'video/x-raw(memory:NVMM),format=NV12' '!' mux.sink_0
