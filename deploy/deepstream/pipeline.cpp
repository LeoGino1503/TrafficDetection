#include <gst/gst.h>
#include <gst/video/video.h>
#include <gstnvdsmeta.h>
#include <nvbufsurface.h>
#include <nvdsmeta.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <csignal>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using NS = std::chrono::nanoseconds;
using Tick = long long;
using Point = std::pair<unsigned, unsigned>;
constexpr guint64 no_id = std::numeric_limits<guint64>::max();

volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

Tick now() {
    return std::chrono::duration_cast<NS>(Clock::now().time_since_epoch()).count();
}

double ms(Tick start, Tick end) { return (end - start) / 1e6; }

std::string env(const char* name, const char* fallback = "") {
    const char* value = std::getenv(name);
    return value ? value : fallback;
}

const char* vehicle(int id) {
    switch (id) {
        case 1: return "bicycle";
        case 2: return "car";
        case 3: return "motorcycle";
        case 5: return "bus";
        case 7: return "truck";
        default: return "";
    }
}

class FrameLog {
public:
    FrameLog() : output("/run-out/frames.jsonl"), worker([this] { drain(); }) {}
    ~FrameLog() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            closed = true;
        }
        cv.notify_one();
        worker.join();
    }
    void put(std::string line) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending.emplace_back(std::move(line));
        }
        cv.notify_one();
    }
private:
    void drain() {
        std::unique_lock<std::mutex> lock(mutex);
        while (!pending.empty() || !closed) {
            cv.wait(lock, [&] { return closed || !pending.empty(); });
            std::deque<std::string> lines;
            lines.swap(pending);
            lock.unlock();
            for (const auto& line : lines) output << line << '\n';
            if (!lines.empty()) output.flush();
            lock.lock();
        }
    }
    std::ofstream output;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<std::string> pending;
    bool closed = false;
    std::thread worker;
};

struct Box {
    float x, y, width, height, score;
    int class_id;
    guint64 id = no_id;
};

Box object_box(NvDsObjectMeta* object) {
    const auto& r = object->rect_params;
    return {r.left, r.top, r.width, r.height, object->confidence, object->class_id};
}

float iou(const Box& a, const Box& b) {
    const float w = std::max(0.F, std::min(a.x+a.width, b.x+b.width) - std::max(a.x,b.x));
    const float h = std::max(0.F, std::min(a.y+a.height,b.y+b.height) - std::max(a.y,b.y));
    const float area = w*h;
    return area / std::max(1.F, a.width*a.height + b.width*b.height - area);
}

struct Trail {
    unsigned observed = 0;
    std::deque<Point> points;
};

struct Frame {
    unsigned ordinal = 0;
    GstClockTime pts = GST_CLOCK_TIME_NONE;
    Tick decoded = 0, muxed = 0, detected = 0, tracked = 0, osd = 0;
    unsigned tracked_count = 0;
    std::vector<Box> boxes;
};

class Preview {
public:
    bool open(unsigned width, unsigned height) {
        XInitThreads();
        connection = XOpenDisplay(nullptr);
        if (!connection) return false;
        screen = DefaultScreen(connection);
        depth = DefaultDepth(connection, screen);
        visual = DefaultVisual(connection, screen);
        if ((depth != 24 && depth != 32) || visual->red_mask != 0xff0000 ||
            visual->green_mask != 0xff00 || visual->blue_mask != 0xff) return false;
        window = XCreateSimpleWindow(connection, RootWindow(connection, screen), 0, 0,
                                     width, height, 0, 0, BlackPixel(connection, screen));
        XStoreName(connection, window, "Traffic Detection | DeepStream");
        XSelectInput(connection, window, KeyPressMask);
        close_event = XInternAtom(connection, "WM_DELETE_WINDOW", False);
        XSetWMProtocols(connection, window, &close_event, 1);
        graphics = XCreateGC(connection, window, 0, nullptr);
        XMapWindow(connection, window);
        XFlush(connection);
        return true;
    }

    ~Preview() {
        if (!connection) return;
        if (graphics) XFreeGC(connection, graphics);
        if (window) XDestroyWindow(connection, window);
        XCloseDisplay(connection);
    }

    void render(GstBuffer* buffer) {
        while (XPending(connection)) {
            XEvent event;
            XNextEvent(connection, &event);
            if (event.type == ClientMessage && static_cast<Atom>(event.xclient.data.l[0]) == close_event)
                closed = true;
            if (event.type == KeyPress) {
                const auto key = XLookupKeysym(&event.xkey, 0);
                if (key == XK_q || key == XK_Escape) closed = true;
            }
        }
        if (closed) return;
        GstMapInfo info = GST_MAP_INFO_INIT;
        if (!gst_buffer_map(buffer, &info, GST_MAP_READ)) {
            failed = true;
            return;
        }
        auto* surface = reinterpret_cast<NvBufSurface*>(info.data);
        if (!surface->numFilled || NvBufSurfaceMap(surface, 0, 0, NVBUF_MAP_READ) != 0) {
            gst_buffer_unmap(buffer, &info);
            failed = true;
            return;
        }
        const auto& params = surface->surfaceList[0];
        const auto width = params.width;
        const auto height = params.height;
        const auto* rgba = static_cast<const std::uint8_t*>(params.mappedAddr.addr[0]);
        pixels.resize(std::size_t(width) * height);
        for (unsigned y = 0; y < height; ++y) {
            const auto* row = reinterpret_cast<const std::uint32_t*>(rgba + y * params.pitch);
            auto* rgb = pixels.data() + std::size_t(y) * width;
            for (unsigned x = 0; x < width; ++x) {
                const auto pixel = row[x];
                rgb[x] = ((pixel & 0xff) << 16) | (pixel & 0xff00) | ((pixel >> 16) & 0xff);
            }
        }
        NvBufSurfaceUnMap(surface, 0, 0);
        gst_buffer_unmap(buffer, &info);
        auto* image = XCreateImage(connection, visual, depth, ZPixmap, 0,
            reinterpret_cast<char*>(pixels.data()), width, height, 32, 0);
        if (!image) {
            failed = true;
            return;
        }
        XPutImage(connection, window, graphics, image, 0, 0, 0, 0, width, height);
        image->data = nullptr;
        XDestroyImage(image);
        XFlush(connection);
    }

    std::atomic<bool> closed{false};
    std::atomic<bool> failed{false};

private:
    Display* connection = nullptr;
    Visual* visual = nullptr;
    Window window = 0;
    GC graphics = nullptr;
    Atom close_event = 0;
    int screen = 0, depth = 0;
    std::vector<std::uint32_t> pixels;
};

class Application {
public:
    Application()
        : live(env("TD_SOURCE") == "rtsp"), display(env("TD_DISPLAY") == "1"),
          pace(!live && env("TD_PACE") == "source"),
          width(std::stoul(env("TD_WIDTH"))), height(std::stoul(env("TD_HEIGHT"))),
          warmup(std::stoul(env("TD_WARMUP", "0"))),
          frames_limit(std::stoul(env("TD_FRAMES", "0"))),
          duration(std::stod(env("TD_DURATION", "0"))), gpu(std::stoi(env("TD_GPU", "0"))) {}

    int run() {
        if (!setup()) {
            std::cerr << "Could not create DeepStream elements or link the pipeline\n";
            release();
            return 1;
        }
        auto* bus = gst_element_get_bus(pipeline);
        bool failed = gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE;
        bool eos = false;
        while (!failed && !eos && !interrupted && !finished && !resolution_changed &&
               !preview.closed && !preview.failed) {
            GstMessage* msg = gst_bus_timed_pop_filtered(bus, 100 * GST_MSECOND,
                static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
            if (!msg) {
                const auto last = last_decoded.load();
                if (ms(last ? last : started, now()) > (live ? 12000 : 45000)) {
                    failed = true;
                    std::cerr << "Video decoder timed out\n";
                }
                continue;
            }
            failed = GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR;
            eos = GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS;
            if (failed && !live) {
                GError* error = nullptr;
                gst_message_parse_error(msg, &error, nullptr);
                if (error) {
                    std::cerr << "DeepStream error: " << error->message << '\n';
                    g_error_free(error);
                }
            }
            gst_message_unref(msg);
        }
        stopped = true;
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(bus);
        release();
        if (failed || resolution_changed || preview.failed || (live && eos && !finished && !interrupted)) {
            std::cerr << "DeepStream video processing failed\n";
            return 1;
        }
        return processed > warmup ? 0 : 1;
    }

private:
    bool setup() {
        started = now();
        pipeline = gst_pipeline_new("traffic");
        GstElement* source = add("uridecodebin", "source");
        GstElement* queue = add("queue", "decoded-queue");
        GstElement* cpu = add("videoconvert", "cpu-convert");
        GstElement* raw = add("capsfilter", "cpu-nv12");
        GstElement* nv = add("nvvideoconvert", "gpu-upload");
        GstElement* nv12 = add("capsfilter", "nvmm-input");
        GstElement* mux = add("nvstreammux", "mux");
        GstElement* infer = add("nvinfer", "infer");
        GstElement* tracker = add("nvtracker", "tracker");
        GstElement* color = add("nvvideoconvert", "osd-convert");
        GstElement* rgba = add("capsfilter", "osd-rgba");
        GstElement* osd = add("nvdsosd", "osd");
        GstElement* sink = add("fakesink", "sink");
        if (!source || !queue || !cpu || !raw || !nv || !nv12 || !mux ||
            !infer || !tracker || !color || !rgba || !osd || !sink) return false;

        auto uri = live ? env("RTSP_URL") : "file:///video/input";
        g_object_set(source, "uri", uri.c_str(), nullptr);
        g_signal_connect(source, "deep-element-added", G_CALLBACK(+[](
            GstBin*, GstBin*, GstElement* element, gpointer
        ) {
            auto* factory = gst_element_get_factory(element);
            if (factory && gst_element_factory_list_is_type(factory,
                    GST_ELEMENT_FACTORY_TYPE_DECODER | GST_ELEMENT_FACTORY_TYPE_MEDIA_VIDEO)) {
                std::ofstream("/run-out/decoder.txt") << GST_OBJECT_NAME(factory) << '\n';
            }
        }), nullptr);
        g_signal_connect(source, "pad-added", G_CALLBACK(+[](GstElement*, GstPad* pad, gpointer target) {
            auto* caps = gst_pad_get_current_caps(pad);
            if (!caps) return;
            auto* type = gst_structure_get_name(gst_caps_get_structure(caps, 0));
            if (g_str_has_prefix(type, "video/x-raw")) {
                auto* input = gst_element_get_static_pad(static_cast<GstElement*>(target), "sink");
                if (!gst_pad_is_linked(input)) gst_pad_link(pad, input);
                gst_object_unref(input);
            }
            gst_caps_unref(caps);
        }), queue);
        if (live) {
            g_signal_connect(source, "source-setup", G_CALLBACK(+[](GstElement*, GstElement* rtspsrc, gpointer) {
                if (g_object_class_find_property(G_OBJECT_GET_CLASS(rtspsrc), "protocols")) {
                    g_object_set(rtspsrc, "protocols", env("RTSP_TRANSPORT", "tcp") == "tcp" ? 4 : 1,
                                 "tcp-timeout", static_cast<guint64>(5000000), "latency", 200U,
                                 "drop-on-latency", FALSE, nullptr);
                }
            }), nullptr);
        }
        g_object_set(queue, "max-size-buffers", 1U, "max-size-time", static_cast<guint64>(0),
                     "max-size-bytes", 0U, nullptr);
        set_caps(raw, "video/x-raw,format=NV12");
        set_caps(nv12, "video/x-raw(memory:NVMM),format=NV12");
        set_caps(rgba, "video/x-raw(memory:NVMM),format=RGBA");
        g_object_set(nv, "gpu-id", gpu, nullptr);
        g_object_set(color, "gpu-id", gpu, nullptr);
        g_object_set(mux, "batch-size", 1U, "width", width, "height", height, "gpu-id", gpu,
                     "live-source", live, "enable-padding", TRUE, "batched-push-timeout", 40000,
                     "attach-sys-ts", FALSE, nullptr);
        g_object_set(infer, "config-file-path", "/run-data/infer.txt", nullptr);
        constexpr auto sdk = "/opt/nvidia/deepstream/deepstream";
        const auto tracker_lib = std::string(sdk) + "/lib/libnvds_nvmultiobjecttracker.so";
        g_object_set(tracker, "tracker-width", 640U, "tracker-height", 384U,
                     "ll-lib-file", tracker_lib.c_str(), "ll-config-file", "/app/nvdcf.yml",
                     "display-tracking-id", FALSE, "gpu-id", gpu, nullptr);
        g_object_set(osd, "process-mode", 0, "display-text", TRUE, "gpu-id", gpu, nullptr);
        g_object_set(sink, "sync", FALSE, "async", FALSE, "qos", FALSE,
                     "enable-last-sample", FALSE, nullptr);
        if (!gst_element_link_many(queue, cpu, raw, nv, nv12, nullptr) ||
            !gst_element_link_pads(nv12, "src", mux, "sink_0") ||
            !gst_element_link_many(mux, infer, tracker, color, rgba, osd, nullptr)) return false;
        if (display) {
            if (!preview.open(width, height)) {
                std::cerr << "Cannot open an X11 TrueColor display\n";
                return false;
            }
            // Preserve CPU addressability after the in-place CPU OSD on dGPU.
            g_object_set(color, "nvbuf-memory-type", NVBUF_MEM_CUDA_UNIFIED, nullptr);
        }
        if (!gst_element_link(osd, sink)) return false;
        probe<&Application::on_decoded>(raw, "src");
        probe<&Application::on_mux>(mux, "src");
        probe<&Application::on_detected>(infer, "src");
        probe<&Application::on_tracked>(tracker, "src");
        probe<&Application::on_osd_input>(osd, "sink");
        probe<&Application::on_output>(osd, "src");
        return true;
    }

    GstElement* add(const char* type, const char* name) {
        auto* element = gst_element_factory_make(type, name);
        if (element) gst_bin_add(GST_BIN(pipeline), element);
        else std::cerr << "Missing plugin: " << type << '\n';
        return element;
    }

    static void set_caps(GstElement* element, const char* spec) {
        auto* caps = gst_caps_from_string(spec);
        g_object_set(element, "caps", caps, nullptr);
        gst_caps_unref(caps);
    }

    void release() {
        if (pipeline) gst_object_unref(pipeline);
    }

    template<GstPadProbeReturn (Application::* Method)(GstPad*, GstBuffer*)>
    void probe(GstElement* element, const char* name) {
        auto* pad = gst_element_get_static_pad(element, name);
        gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER,
            +[](GstPad* pad, GstPadProbeInfo* info, gpointer self) {
                return (static_cast<Application*>(self)->*Method)(pad, GST_PAD_PROBE_INFO_BUFFER(info));
            }, this, nullptr);
        gst_object_unref(pad);
    }

    GstPadProbeReturn on_decoded(GstPad* pad, GstBuffer* buffer) {
        if (stopped || interrupted || (frames_limit && admitted >= warmup + frames_limit)) {
            return GST_PAD_PROBE_DROP;
        }
        auto* caps = gst_pad_get_current_caps(pad);
        GstVideoInfo info;
        const bool valid = caps && gst_video_info_from_caps(&info, caps);
        if (caps) gst_caps_unref(caps);
        if (!valid || static_cast<unsigned>(info.width) != width ||
            static_cast<unsigned>(info.height) != height) {
            resolution_changed = true;
            return GST_PAD_PROBE_DROP;
        }
        auto pts = GST_BUFFER_PTS(buffer);
        // qtdemux can offset buffer timestamps for MP4 edit lists and B-frames.
        // Record media time, matching the file timeline used by PyAV.
        if (!live && GST_CLOCK_TIME_IS_VALID(pts)) {
            if (auto* event = gst_pad_get_sticky_event(pad, GST_EVENT_SEGMENT, 0)) {
                const GstSegment* segment = nullptr;
                gst_event_parse_segment(event, &segment);
                if (segment && segment->format == GST_FORMAT_TIME) {
                    const auto media_time = gst_segment_to_stream_time(segment, GST_FORMAT_TIME, pts);
                    if (GST_CLOCK_TIME_IS_VALID(media_time)) pts = media_time;
                }
                gst_event_unref(event);
            }
        }
        if (pace && GST_CLOCK_TIME_IS_VALID(pts)) {
            if (!GST_CLOCK_TIME_IS_VALID(first_pts)) {
                first_pts = pts;
                pacing_started = now();
            }
            const auto goal = pacing_started + static_cast<Tick>(pts >= first_pts ? pts - first_pts : 0);
            while (!stopped && !interrupted && now() < goal) {
                std::this_thread::sleep_for(NS(std::min<Tick>(goal - now(), 10000000)));
            }
        }
        if (stopped || interrupted) return GST_PAD_PROBE_DROP;
        Frame frame;
        frame.ordinal = ++admitted;
        frame.pts = pts;
        frame.decoded = now();
        last_decoded = frame.decoded;
        const std::lock_guard<std::mutex> lock(mutex);
        incoming.push_back(std::move(frame));
        return GST_PAD_PROBE_OK;
    }

    GstPadProbeReturn on_mux(GstPad*, GstBuffer* buffer) {
        const auto stamp = now();
        auto* batch = gst_buffer_get_nvds_batch_meta(buffer);
        if (!batch) return GST_PAD_PROBE_OK;
        const std::lock_guard<std::mutex> lock(mutex);
        for (auto* p = batch->frame_meta_list; p; p = p->next) {
            auto* meta = static_cast<NvDsFrameMeta*>(p->data);
            if (incoming.empty()) continue;
            Frame data = std::move(incoming.front());
            incoming.pop_front();
            data.muxed = stamp;
            active.emplace(meta->frame_num, std::move(data));
        }
        return GST_PAD_PROBE_OK;
    }

    GstPadProbeReturn on_detected(GstPad*, GstBuffer* buffer) {
        const auto stamp = now();
        return for_frames(buffer, [stamp](NvDsBatchMeta*, NvDsFrameMeta* meta, Frame& frame) {
            frame.detected = stamp;
            for (auto* p = meta->obj_meta_list; p; p = p->next) {
                auto* object = static_cast<NvDsObjectMeta*>(p->data);
                if (object->unique_component_id == 1 && *vehicle(object->class_id)) {
                    auto box = object_box(object);
                    const auto max_x = float(meta->source_frame_width);
                    const auto max_y = float(meta->source_frame_height);
                    const float right = std::clamp(box.x + box.width, 0.F, max_x);
                    const float bottom = std::clamp(box.y + box.height, 0.F, max_y);
                    box.x = std::clamp(box.x, 0.F, max_x);
                    box.y = std::clamp(box.y, 0.F, max_y);
                    box.width = right - box.x;
                    box.height = bottom - box.y;
                    if (box.width > 0 && box.height > 0) frame.boxes.push_back(box);
                }
            }
        });
    }

    GstPadProbeReturn on_tracked(GstPad*, GstBuffer* buffer) {
        return for_frames(buffer, [](NvDsBatchMeta*, NvDsFrameMeta* meta, Frame& frame) {
            for (auto* p = meta->obj_meta_list; p; p = p->next) {
                auto* object = static_cast<NvDsObjectMeta*>(p->data);
                if (object->object_id == no_id || object->confidence < 0) continue;
                const auto& original = object->detector_bbox_info.org_bbox_coords;
                Box previous{original.left, original.top, original.width, original.height,
                             object->confidence, object->class_id};
                auto best = frame.boxes.end();
                float score = 0.5F;
                for (auto current = frame.boxes.begin(); current != frame.boxes.end(); ++current) {
                    if (current->class_id != previous.class_id || current->id != no_id) continue;
                    float overlap = iou(*current, previous);
                    if (overlap > score) {
                        best = current;
                        score = overlap;
                    }
                }
                if (best != frame.boxes.end()) {
                    best->id = object->object_id;
                    ++frame.tracked_count;
                }
            }
            frame.tracked = now();
        });
    }

    GstPadProbeReturn on_osd_input(GstPad*, GstBuffer* buffer) {
        return for_frames(buffer, [this](NvDsBatchMeta* batch, NvDsFrameMeta* meta, Frame& frame) {
            frame.osd = now();
            annotate(batch, meta, frame);
        });
    }

    GstPadProbeReturn on_output(GstPad*, GstBuffer* buffer) {
        const Tick stamp = now();
        for_frames(buffer, [this, stamp](NvDsBatchMeta*, NvDsFrameMeta* meta, Frame& frame) {
            if (!processed) first_output = frame.decoded;
            ++processed;
            const bool in_window = !finished && (!frames_limit || processed <= warmup + frames_limit);
            if (in_window && processed > warmup) {
                std::ostringstream row;
                row << std::setprecision(12) << "{\"frame\":" << frame.ordinal << ",\"start_ns\":"
                    << frame.decoded << ",\"end_ns\":" << stamp << ",\"pts_s\":";
                if (GST_CLOCK_TIME_IS_VALID(frame.pts)) row << double(frame.pts) / GST_SECOND;
                else row << "null";
                row << ",\"detections\":" << frame.boxes.size() << ",\"tracked\":" << frame.tracked_count
                    << ",\"latency_ms\":{\"upload_mux\":" << ms(frame.decoded, frame.muxed)
                    << ",\"detection_group\":" << ms(frame.muxed, frame.detected)
                    << ",\"tracking\":" << ms(frame.detected, frame.tracked)
                    << ",\"osd\":" << ms(frame.osd, stamp)
                    << ",\"decoded_to_overlay\":" << ms(frame.decoded, stamp) << "}}";
                log.put(row.str());
            }
            last_metrics = {ms(frame.decoded, frame.muxed), ms(frame.muxed, frame.detected),
                            ms(frame.detected, frame.tracked), ms(frame.osd, stamp),
                            ms(frame.decoded, stamp)};
            active.erase(meta->frame_num);
            if ((frames_limit && processed >= warmup + frames_limit) ||
                (duration > 0 && ms(first_output, stamp) >= duration * 1000)) finished = true;
        });
        if (display && !stopped && !preview.closed) preview.render(buffer);
        return GST_PAD_PROBE_OK;
    }

    template<class Func>
    GstPadProbeReturn for_frames(GstBuffer* buffer, Func operation) {
        auto* batch = gst_buffer_get_nvds_batch_meta(buffer);
        if (!batch) return GST_PAD_PROBE_OK;
        const std::lock_guard<std::mutex> lock(mutex);
        for (auto* p = batch->frame_meta_list; p; p = p->next) {
            auto* meta = static_cast<NvDsFrameMeta*>(p->data);
            auto item = active.find(meta->frame_num);
            if (item != active.end()) operation(batch, meta, item->second);
        }
        return GST_PAD_PROBE_OK;
    }

    static void text(NvOSD_TextParams& out, const std::string& label, unsigned x, unsigned y, unsigned size) {
        out.display_text = g_strdup(label.c_str());
        out.x_offset = x;
        out.y_offset = y;
        out.font_params.font_name = const_cast<char*>("Sans");
        out.font_params.font_size = size;
        out.font_params.font_color = {1, 1, 1, 1};
        out.set_bg_clr = 1;
        out.text_bg_clr = {0.04, 0.04, 0.04, 0.95};
    }

    void annotate(NvDsBatchMeta* batch, NvDsFrameMeta* meta, Frame& frame) {
        // Restore every detector box for display. NvDCF may suppress an
        // unconfirmed detection, and its filtered box can move the anchor.
        for (auto* p = meta->obj_meta_list; p; p = p->next) {
            auto* object = static_cast<NvDsObjectMeta*>(p->data);
            object->rect_params.border_width = 0;
            object->rect_params.has_bg_color = 0;
            if (object->text_params.display_text) object->text_params.display_text[0] = '\0';
        }
        auto* display_meta = nvds_acquire_display_meta_from_pool(batch);
        auto batch_full = [&] {
            nvds_add_display_meta_to_frame(meta, display_meta);
            display_meta = nvds_acquire_display_meta_from_pool(batch);
        };
        if (now() - overlay_refresh > 1000000000LL) {
            overlay_refresh = now();
            overlay.clear();
            std::ifstream resources("/run-out/overlay.txt");
            for (std::string line; std::getline(resources, line) && overlay.size() < 4;)
                overlay.push_back(line);
            if (overlay.empty()) overlay = {"FPS process N/A | source N/A",
                "Process CPU N/A | RSS N/A", "Device GPU N/A | VRAM N/A", "Process VRAM N/A"};
            std::ostringstream line;
            line << std::fixed << std::setprecision(1);
            if (processed) {
                line << "Upload/mux " << last_metrics[0] << " | nvinfer " << last_metrics[1]
                     << " | track " << last_metrics[2] << " | OSD " << last_metrics[3]
                     << " | total " << last_metrics[4] << " ms";
            } else {
                line << "Latency (ms): N/A";
            }
            overlay.push_back(line.str());
        }
        unsigned overlay_y = 8;
        const unsigned font = std::clamp(width / 105, 12U, 26U);
        for (const auto& line : overlay) {
            text(display_meta->text_params[display_meta->num_labels++], line, 8, overlay_y, font);
            overlay_y += font + 7;
        }
        for (const auto& box : frame.boxes) {
            const auto id = box.id;
            const NvOSD_ColorParams color = id == no_id ? NvOSD_ColorParams{1, .75, .3, 1}
                : NvOSD_ColorParams{.3 + (id * 29 % 60)/100., .3 + (id * 53 % 60)/100.,
                                   .3 + (id * 71 % 60)/100., 1};
            if (display_meta->num_rects == MAX_ELEMENTS_IN_DISPLAY_META ||
                display_meta->num_labels == MAX_ELEMENTS_IN_DISPLAY_META) batch_full();
            auto& r = display_meta->rect_params[display_meta->num_rects++];
            r = {};
            r.left = box.x;
            r.top = box.y;
            r.width = box.width;
            r.height = box.height;
            r.border_width = 2;
            r.border_color = color;
            std::ostringstream label;
            label << vehicle(box.class_id) << ' ' << std::setprecision(2) << std::fixed << box.score;
            if (id != no_id) label << " #" << id;
            text(display_meta->text_params[display_meta->num_labels++], label.str(),
                 static_cast<unsigned>(std::max(0.F, box.x)),
                 static_cast<unsigned>(std::max(0.F, box.y - 16)), 12);
            if (id != no_id) {
                auto& trail = trails[id];
                trail.observed = frame.ordinal;
                const auto x = std::clamp(box.x + box.width/2, 0.F, float(width - 1));
                const auto y = std::clamp(box.y + box.height, 0.F, float(height - 1));
                trail.points.emplace_back(std::lround(x), std::lround(y));
                if (trail.points.size() > 24) trail.points.pop_front();
                if (display_meta->num_circles == MAX_ELEMENTS_IN_DISPLAY_META) batch_full();
                auto& dot = display_meta->circle_params[display_meta->num_circles++];
                dot = {};
                dot.xc = trail.points.back().first;
                dot.yc = trail.points.back().second;
                dot.radius = 3;
                dot.circle_color = color;
                dot.has_bg_color = 1;
                dot.bg_color = color;
                for (std::size_t i = 1; i < trail.points.size(); ++i) {
                    if (display_meta->num_lines == MAX_ELEMENTS_IN_DISPLAY_META) batch_full();
                    auto& line = display_meta->line_params[display_meta->num_lines++];
                    line = {trail.points[i-1].first, trail.points[i-1].second,
                            trail.points[i].first, trail.points[i].second, 2, color};
                }
            }
        }
        for (auto it = trails.begin(); it != trails.end();) {
            // NvDCF's shipped performance profile expires targets within this horizon.
            if (frame.ordinal - it->second.observed > trail_expiration) it = trails.erase(it);
            else ++it;
        }
        nvds_add_display_meta_to_frame(meta, display_meta);
    }

    const bool live, display, pace;
    const unsigned width, height, warmup, frames_limit;
    const double duration;
    const int gpu;
    static constexpr unsigned trail_expiration = 15;
    GstElement* pipeline = nullptr;
    Tick started = 0, pacing_started = 0, first_output = 0, overlay_refresh = 0;
    GstClockTime first_pts = GST_CLOCK_TIME_NONE;
    std::atomic<Tick> last_decoded{0};
    std::atomic<bool> stopped{false}, finished{false}, resolution_changed{false};
    unsigned admitted = 0, processed = 0;
    FrameLog log;
    Preview preview;
    std::mutex mutex;
    std::deque<Frame> incoming;
    std::unordered_map<int, Frame> active;
    std::unordered_map<guint64, Trail> trails;
    std::array<double, 5> last_metrics{};
    std::vector<std::string> overlay;
};

int main(int argc, char** argv) {
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    g_unsetenv("USE_NEW_NVSTREAMMUX");
    gst_init(&argc, &argv);
    try {
        return Application().run();
    } catch (const std::exception&) {
        std::cerr << "Invalid DeepStream configuration\n";
        return 1;
    }
}
