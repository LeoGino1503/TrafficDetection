ARG DEEPSTREAM_BASE=nvcr.io/nvidia/deepstream:6.4-samples-multiarch@sha256:42df0204aea0b4aef85f972742716ed97a6881a26e7982b304eadcc99b7e20ae
FROM ${DEEPSTREAM_BASE} AS dependencies
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
      g++ pkg-config libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
      gstreamer1.0-libav gstreamer1.0-x gstreamer1.0-plugins-good \
    && rm -rf /var/lib/apt/lists/*
RUN apt-get update -qq && apt-get install -y --no-install-recommends cuda-crt-12-3 \
    && rm -rf /var/lib/apt/lists/*
RUN bash /opt/nvidia/deepstream/deepstream/user_additional_install.sh \
    && rm -rf /var/lib/apt/lists/*
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video,graphics,display
ENV GST_PLUGIN_FEATURE_RANK=nvv4l2decoder:NONE,nvh264dec:NONE,nvh265dec:NONE
WORKDIR /app

FROM dependencies AS pipeline
COPY deploy/deepstream/ /app/
RUN sdk=/opt/nvidia/deepstream/deepstream; \
    sed -E 's/(maxShadowTrackingAge: )([0-9]+)/\115/' \
       "$sdk/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml" > /app/nvdcf.yml && \
    g++ -std=c++17 -O2 -Wall -Wextra -fPIC -shared -I"$sdk/sources/includes" -I/usr/local/cuda/include \
       parser.cpp -o parser.so && \
    g++ -std=c++17 -O2 -Wall -Wextra -pthread -I"$sdk/sources/includes" -I/usr/local/cuda/include \
       pipeline.cpp -o pipeline -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -Wl,--allow-shlib-undefined \
       -lnvdsgst_meta -lnvds_meta -lnvbufsurface $(pkg-config --cflags --libs gstreamer-video-1.0 x11)
ENTRYPOINT ["/app/pipeline"]
