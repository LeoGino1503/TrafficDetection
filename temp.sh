# Run Stream
gst-launch-1.0 -v \
    nvurisrcbin uri="$RTSP_URL" \
    ! queue \
    ! nvvideoconvert \
    ! fpsdisplaysink \
        video-sink=nveglglessink \
        text-overlay=false \
        sync=false

python3 -m src.deepstream.main