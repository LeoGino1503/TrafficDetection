FROM nvcr.io/nvidia/deepstream:6.4-gc-triton-devel AS parser
COPY parser.cpp /tmp/parser.cpp
RUN g++ -std=c++17 -O2 -fPIC -shared -Wl,-z,defs \
    -I/opt/nvidia/deepstream/deepstream/sources/includes -I/usr/local/cuda/include \
    /tmp/parser.cpp -o /tmp/libnvdsinfer_yolo26_parser.so

FROM nvcr.io/nvidia/deepstream:6.4-samples-multiarch
USER root
RUN bash /opt/nvidia/deepstream/deepstream/user_additional_install.sh \
    && apt-get update \
    && apt-get install -y --no-install-recommends gstreamer1.0-libav gstreamer1.0-plugins-ugly \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=parser /tmp/libnvdsinfer_yolo26_parser.so /app/
COPY infer.txt labels.txt run.sh /app/
ENTRYPOINT ["/bin/bash", "/app/run.sh"]
