# TrafficDetection

TrafficDetection phát hiện và theo dõi đối tượng giao thông bằng YOLO26. Có thể chạy bằng DeepStream hoặc bằng ứng dụng Python.

| Điểm chạy | Nguồn video | Suy luận và tracking |
| --- | --- | --- |
| [DeepStream](src/deepstream/main.py) | Camera RTSP | TensorRT FP32, ROI theo lịch, NvDCF |
| [Ứng dụng Python](main.py) | Camera RTSP hoặc MP4 | ONNX Runtime, OpenVINO hoặc TensorRT, tracker tùy chọn |

## Chạy DeepStream

Cần Linux x86_64, GPU NVIDIA, driver, NVIDIA Container Toolkit và phiên X11 có thể truy cập từ container. Đặt `RTSP_URL` trong `.env` và chỉnh thiết lập ứng dụng trong [configs/config.conf](configs/config.conf). Docker Compose truyền `RTSP_URL` và `DISPLAY` vào container.

```bash
docker compose up -d deepstream
docker compose logs -f deepstream
```

Sau khi log hiện `[CHECK] Monitoring OK`, thoát chế độ xem log bằng Ctrl+C rồi khởi động ứng dụng.

```bash
docker compose exec deepstream python3 -m src.deepstream.main
```

Compose build `models/yolo26s_dynamic_fp32.engine` từ `models/yolo26s_dynamic.onnx` khi thiếu engine hoặc ONNX mới hơn. Profile hỗ trợ batch 1–4 và kích thước đầu vào 320–960 pixel theo bội số của 32. Cấu hình hiện dùng 640 × 640.

### Chế độ suy luận và ROI

| `[inference] mode` | Cách xử lý |
| --- | --- |
| `sequential` | Xử lý lần lượt các ROI đến lịch, mỗi lượt TensorRT có batch 1. |
| `dynamic_batch` | Gom các ROI đến lịch trên cùng một frame, chạy ngay với số ROI hiện có và chia lượt khi vượt giới hạn engine. |

Khởi động lại tiến trình DeepStream sau khi đổi `mode`. Cấu hình từng vùng nằm trong [configs/rois.json](configs/rois.json). Mỗi ROI có `target_fps` và `priority` riêng. `bbox_hold_seconds` giữ khung hiển thị theo class sau lần phát hiện gần nhất. Cấu hình hiện giữ khung đèn giao thông (class 9) tối đa 2,2 giây trong ROI chạy detect ở 1 FPS.

### Lưu minh chứng từng bước

Đặt `[evidence] evidence-enabled = true` trong [configs/config.conf](configs/config.conf). Mỗi lần chạy tạo một bộ minh chứng có dấu thời gian trong `runs/evd/dynamic_batch/` hoặc `runs/evd/sequential/`. Container cần mount `./runs:/app/runs`. Log `[EVIDENCE] Saved` in đường dẫn sau khi lưu xong.

`startup-frame/` và mục `startup` trong `evidence.json` ghi thời gian khởi tạo engine, từng lượt warmup và frame đầu tiên. Sau khi nhận đầu ra đầu tiên, EVD ghi **1 giây video theo PTS** vào các thư mục `frame-NNNN/`. Mỗi frame ghi cả PTS và thời điểm đến inference probe theo đồng hồ monotonic. Khi thoát sớm, `window_complete` là `false`. Nếu camera gửi nhanh hơn giới hạn `[display] fps = 5`, số ảnh đầu vào có thể lớn hơn số ảnh đầu ra.

- `inference.roi_metrics` ghi thời gian xử lý CPU của từng ROI. `execution_index` liên kết ROI với `inference.executions`. Mỗi lượt TensorRT ghi đúng một lần các thời gian H2D, GPU, D2H và backend, cùng shape thực tế, batch size, danh sách ROI theo input slot và số ROI giả. Cấu hình profile min/opt/max và giới hạn thực tế của chế độ nằm trong `engine`.
- `nvdcf_input` ghi `bInferDone` và các detection chuyển sang NvDCF. `tracking` ghi confidence, ID, box và thay đổi class quan sát được theo track ID. So sánh box và các cặp khác class có IoU từ 0.5 trở lên chỉ là đối chiếu hình học. Binding DeepStream 6.4 đang dùng không cung cấp trạng thái vòng đời từng track hoặc lý do từ chối liên kết.
- `resources` là mẫu CPU, GPU, RAM và VRAM mới nhất có timestamp riêng. `evd_sync_overhead_ms` và `evd_writer_before_manifest_ms` ghi các phần chi phí thu thập và ghi ảnh. Để lấy benchmark thông thường, tắt EVD và bật `[benchmark] report-enabled`. Ứng dụng bỏ qua xuất benchmark khi bật EVD để tránh ảnh hưởng từ việc thu thập và ghi ảnh.
- Khi không có ROI đến lịch, pipeline bỏ qua trích ảnh CPU tại inference probe trong chế độ thông thường. Trong cửa sổ EVD, frame đó vẫn có ảnh đầu vào và trạng thái `no_roi_due`. Frame bị giới hạn tốc độ hiển thị có trạng thái `fps_limit_drop`.

### Kết quả benchmark DeepStream

Bảng giữ nguyên số liệu trong báo cáo ngày 07/12/2026. Mỗi ô ghi **trung bình / lớn nhất**. [Tải CSV gốc](reports/report_Compare_DeepStream_Normal_2612071117.csv)

| Chỉ số | DeepStream `dynamic_batch` | DeepStream `sequential` | Normal |
| --- | ---: | ---: | ---: |
| Video FPS | 4.7 / 4.9 | 4.4 / 4.9 | 5.0 / 5.0 |
| Detect FPS | 4.9 / 5.1 | 4.7 / 5.1 | 5.0 / 5.0 |
| Thời gian 1 lần detect (ms) | 20.0 / 48.0 | 29.7 / 31.2 | 56.7 / 75.6 |
| CPU tiến trình (%) | 11.9 / 17.8 | 11.2 / 14.8 | 15.2 / 16.4 |
| CPU toàn máy (%) | 13.8 / 27.0 | 12.6 / 19.2 | 16.6 / 25.1 |
| RAM tiến trình (MB) | 827.1 / 853.1 | 765.5 / 816.9 | 1510.1 / 1510.9 |
| RAM toàn máy (%) | 48.0 / 50.3 | 47.2 / 47.9 | 51.2 / 51.4 |
| GPU sử dụng (%) | 14.7 / 36.0 | 11.5 / 27.0 | 4.3 / 9.0 |
| Bộ giải mã NVDEC (%) | 10.3 / 40.0 | 8.1 / 20.0 | 0.0 / 0.0 |
| VRAM của tiến trình (MB) | 778.3 / 780.2 | 728.9 / 764.2 | 198.0 / 198.0 |
| VRAM đã dùng (MB) | 1641.5 / 1723.4 | 1521.7 / 1555.3 | 897.1 / 952.4 |
| Điện năng GPU (W) | 47.2 / 86.1 | 43.5 / 65.5 | 40.8 / 44.6 |
| Nhiệt độ GPU (°C) | 55.9 / 57.0 | 52.6 / 54.0 | 56.3 / 57.0 |
| Xung nhịp GPU (MHz) | 1610.2 / 1771.0 | 1612.7 / 1771.0 | 1607.0 / 1607.0 |

Trong lượt đo này, `dynamic_batch` có thời gian detect trung bình thấp hơn `sequential` (20.0 so với 29.7 ms) và giá trị lớn nhất cao hơn (48.0 so với 31.2 ms). CPU tiến trình lần lượt là **11.9 / 17.8%** và **11.2 / 14.8%**. Cột Normal ghi **15.2 / 16.4%**.

CPU tiến trình được chuẩn hóa theo số CPU logic. Trong chế độ thông thường, inference probe chỉ trích ảnh sang CPU khi có ROI đến lịch detect. Thay đổi này giảm số lần chuyển RGBA sang BGR. Các số trong bảng đến từ các lượt chạy riêng, nên cần đo A/B trên cùng đầu vào để định lượng mức giảm do riêng thay đổi này.

Thời gian detect được đo trên frame có suy luận sau khi pipeline đã nhận đầu ra đầu tiên. Giá trị lớn nhất là max của các mẫu lấy mỗi giây. CSV tổng hợp không lưu batch size của mẫu chậm nhất. Bật `[benchmark] report-enabled = true` và tắt `[evidence] evidence-enabled` để xuất báo cáo khi thoát ứng dụng.

Các mục tiếp theo mô tả kiến trúc và cách chạy ứng dụng Python qua `main.py`.

## 1. Sơ đồ tổng thể

```mermaid
flowchart TD
    ENV["configs/config.conf + RTSP_URL"] --> SETTINGS["Settings: đọc và kiểm tra cấu hình"]
    SETTINGS --> PM["PipelineManager: khởi tạo và điều phối"]
    PM --> FACTORY["InferenceFactory"]
    FACTORY --> MODEL["ONNX / OpenVINO / TensorRT"]
    INPUT["Camera RTSP hoặc video MP4"] --> CAP["Capture worker"]
    CAP --> RAW["SharedData: frame + frame_id"]
    RAW --> INF["InferenceWorker: lấy frame mới nhất"]
    INF --> MODEL
    MODEL --> TRACK["Khôi phục tọa độ ảnh gốc + ObjectTracker nếu bật"]
    TRACK --> RESULT["SharedData: result_frame + detections + result_id"]
    MODEL -->|"tracking tắt"| RESULT
    RESULT --> DRAW["DrawWorker: Drawer + TrailManager"]
    DRAW --> ANNOTATED["SharedData: drawn_frame"]
    ANNOTATED --> DISPLAY["Display: cửa sổ OpenCV trên main thread"]
    ANNOTATED -->|"output-path trong mục mp4"| OUTPUT["MP4Reader ghi video"]
    PM --> MON["SystemMonitor: CPU / RAM / NVIDIA GPU"]
```

Ứng dụng chạy trong **một tiến trình Python**, gồm main thread và bốn luồng nền: đọc nguồn, suy luận, vẽ, giám sát tài nguyên. Các bước trao đổi dữ liệu trong RAM qua `SharedData` và `threading.Lock`.

## 2. Cấu trúc mã nguồn

```text
.
├── main.py                         # Khởi động ứng dụng
├── .env.example                    # Cấu hình mẫu để tạo .env
├── requirements.txt                # Thư viện Python
├── configs/                        # config.conf, ROI và cấu hình DeepStream
├── reports/                        # Báo cáo benchmark CSV
├── src/
│   ├── deepstream/                 # Pipeline GStreamer, ROI, TensorRT và NvDCF
│   ├── configs/settings.py         # Đọc config.conf, tạo Settings, validate
│   ├── pipeline/pipeline_manager.py# Tạo thành phần, start/stop các luồng
│   ├── core/shared_data.py         # Bộ nhớ dùng chung và khóa đồng bộ
│   ├── capture/
│   │   ├── rtsp_reader.py          # Đọc RTSP, reconnect khi lỗi
│   │   └── mp4_reader.py           # Đọc MP4, tùy chọn ghi video kết quả
│   ├── inference/
│   │   ├── base.py                 # Giao diện predict(frame)
│   │   ├── inference_factory.py    # Chọn và import backend
│   │   ├── onnx_backend.py         # ONNX Runtime: DirectML hoặc CUDA
│   │   ├── openvino_backend.py     # OpenVINO chạy CPU
│   │   ├── tensorrt_backend.py     # YOLO .engine qua Ultralytics
│   │   ├── preprocessor.py         # Letterbox, BGR → RGB, tensor NCHW
│   │   ├── postprocessor.py        # Lọc detection, NMS, khôi phục tọa độ
│   │   └── roi.py                  # Crop detector, đổi box về ảnh gốc
│   ├── tracking/object_tracker.py  # Adapter tracker và BoT-SORT tùy biến
│   ├── workers/
│   │   ├── inference_worker.py     # Giới hạn FPS suy luận, công bố kết quả
│   │   └── draw_worker.py          # Cập nhật trail và vẽ kết quả
│   ├── visualization/
│   │   ├── drawer.py              # Bounding box, nhãn ID/class, đường đi
│   │   ├── trail_manager.py       # Lịch sử điểm và vòng đời đường đi
│   │   └── display.py             # Resize, overlay, phím điều khiển
│   └── monitor/monitor.py         # psutil và NVIDIA NVML
├── data/tracking/                 # Các cấu hình tracker YAML
├── models/                        # Trọng số/model đã export
├── tools/                         # Ghi RTSP, so sánh tracker, profiling
└── tests/                         # Kiểm thử và chẩn đoán nguồn video
```

## 3. Vòng đời ứng dụng

1. `main()` tạo `Settings`. Lớp này đọc `configs/config.conf`, ghép đường dẫn model và kiểm tra backend, nguồn video, FPS cùng các tùy chọn tracking. `RTSP_URL` lấy từ môi trường hoặc `.env`, ưu tiên môi trường.
2. `PipelineManager` tạo `SharedData`, model qua `InferenceFactory`, reader, worker, display và monitor. Model được khởi tạo trước khi các luồng xử lý bắt đầu.
3. Nếu `[mp4] enabled = true`, pipeline chọn `MP4Reader`, kể cả khi RTSP cũng được bật. Nếu MP4 tắt, nguồn hợp lệ còn lại là RTSP.
4. `start()` chạy các luồng monitor, capture, inference và draw. `Display.run()` chạy ngay trên main thread.
5. Nhấn `q` hoặc `Esc`, nhấn `Ctrl+C`, hoặc đọc hết MP4 sẽ dẫn tới dừng ứng dụng. `shared.running=False` báo các vòng lặp thoát; pipeline gọi `stop()` và chờ các luồng với timeout. Reader giải phóng capture/writer, display đóng cửa sổ, monitor đóng NVML.

## 4. Đồng bộ dữ liệu và cơ chế ưu tiên frame mới

Các trường quan trọng trong [SharedData](src/core/shared_data.py):

| Trường                                        | Thành phần ghi                          | Ý nghĩa                                                                      |
| ----------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------ |
| `frame`, `frame_id`                         | RTSPReader / MP4Reader                    | Ảnh đầu vào mới nhất và số thứ tự tăng sau mỗi lần đọc          |
| `flow_frames`                                 | `publish_frame()`                       | Tối đa 12 ảnh xám gần nhất khi bật PyrLK                                |
| `result_frame`, `detections`, `result_id` | InferenceWorker                           | Ảnh đã suy luận, kết quả tương ứng, ID frame nguồn                   |
| `pending_trail_updates`                       | InferenceWorker; DrawWorker lấy và xóa | Hàng đợi kết quả để trail không bỏ sót lần cập nhật khi vẽ chậm |
| `drawn_frame`                                 | DrawWorker                                | Ảnh đã vẽ box, nhãn và đường di chuyển                               |
| `connected`, `running`                      | Reader / pipeline / display               | Trạng thái nguồn và vòng đời ứng dụng                                 |
| `inference_ms`, `inference_fps`             | InferenceWorker                           | Thời gian xử lý và tốc độ suy luận đo được                         |

**Đầu vào là một ô chứa frame mới nhất, không phải hàng đợi toàn bộ video.** Capture liên tục ghi đè `shared.frame`. Inference chỉ lấy một frame khi đến lượt xử lý và `frame_id` khác lần trước, rồi sao chép ảnh để chạy model ngoài vùng khóa. Khi camera nhanh hơn model, các frame ở giữa có thể bị bỏ qua để hạn chế tích lũy độ trễ.

Ví dụ: camera phát 25 FPS, `[detection] fps = 5` và `[display] fps = 30`. Khi đủ năng lực xử lý, model chạy khoảng 5 lần/giây và bỏ qua nhiều frame nguồn. Display có thể làm mới cửa sổ khoảng 30 lần/giây, nhưng thường lặp lại cùng một ảnh đã vẽ. Nó ưu tiên `drawn_frame`; chỉ dùng frame đầu vào khi chưa có ảnh đã vẽ. Việc tăng `[display] fps` vì vậy không tạo thêm kết quả nhận diện hoặc nội suy chuyển động.

`[detection] fps` là giới hạn tốc độ bắt đầu suy luận. Nếu mỗi lần `predict()` tốn 300 ms thì đặt 10 FPS vẫn không giúp đạt 10 lần/giây. `inference_ms` bao gồm tiền xử lý, model, hậu xử lý và tracking nằm trong `predict()`; không bao gồm vẽ hay hiển thị.

`DrawWorker` chỉ vẽ khi thấy `result_id` mới. Nếu nhiều kết quả suy luận đến trước một lần vẽ, worker vẫn đưa các kết quả cũ trong `pending_trail_updates` vào `TrailManager`, rồi vẽ ảnh kết quả mới nhất. Vì vậy bộ đếm mất dấu của trail đi theo **kết quả suy luận**, không đi theo số lần refresh màn hình. Hàng đợi này hiện không đặt giới hạn độ dài; nếu khâu vẽ bị nghẽn kéo dài, nó có thể tích lũy dữ liệu.

## 5. Đọc RTSP và MP4

### RTSPReader

- Mở `cv2.VideoCapture` bằng backend FFmpeg. `[rtsp] transport` chọn `udp` hoặc `tcp`, mặc định `udp`.
- Đặt tùy chọn FFmpeg qua `OPENCV_FFMPEG_CAPTURE_OPTIONS` bằng `setdefault()`: nếu biến này đã tồn tại thì giá trị có sẵn được giữ nguyên.
- Yêu cầu timeout mở 10 giây, timeout đọc 5 giây và buffer capture bằng 1. Đây là các thiết lập yêu cầu; hiệu lực phụ thuộc OpenCV/FFmpeg. Nếu API không hỗ trợ tham số timeout, code thử cách mở không truyền chúng.
- Khi đọc lỗi, reader release kết nối, đặt `connected=False`, chờ 2 giây rồi thử lại. Frame đọc được sẽ đi qua `shared.publish_frame()`.

### MP4Reader

- Đọc theo FPS khai báo của video; nếu FPS không hợp lệ thì dùng `[display] fps`. Sau mỗi frame có `sleep(1/fps)`, nên thời gian xử lý cộng thêm có thể khiến phát chậm hơn FPS danh nghĩa.
- Vẫn dùng cơ chế lấy frame mới nhất, nên MP4 trong pipeline chính cũng có thể bỏ qua frame khi suy luận chậm. Đây không phải chế độ phân tích tuần tự mọi frame.
- Đọc hết file sẽ đặt `running=False`; không tự lặp lại video và không có bước chờ xử lý hết các frame cuối.
- Nếu cấu hình `[mp4] output-path`, reader tạo writer `mp4v` theo FPS và kích thước video nguồn. Mỗi lần đọc, nó ghi `drawn_frame` mới nhất đang có; khi chưa có thì ghi ảnh gốc. Vì capture và inference chạy độc lập, ảnh ghi có thể lặp hoặc trễ so với frame vừa đọc, không bảo đảm detection khớp từng frame nguồn.
- Video ghi từ `drawn_frame` có box/trail nhưng không có overlay FPS/trạng thái do `Display` thêm sau đó. Writer hiện không sao chép âm thanh nguồn. `[mp4] output-path` chỉ được sử dụng ở chế độ MP4.

## 6. Suy luận YOLO và lựa chọn backend

[InferenceFactory](src/inference/inference_factory.py) chỉ import module backend được chọn. Các backend cùng trả về danh sách detection để phần còn lại của pipeline không cần biết model chạy bằng runtime nào.

| `[model] backend` | File model                                          | Cách thực thi                                   | Tracking                                |
| --------------------- | --------------------------------------------------- | ------------------------------------------------- | --------------------------------------- |
| `onnx`              | `.onnx`                                           | ONNX Runtime, provider DirectML hoặc CUDA        | Có; tracker khởi tạo với device CPU |
| `openvino`          | `.xml`, kèm các file trọng số IR tương ứng | Compile trên CPU, ưu tiên latency, một stream | Có; tracker khởi tạo với device CPU |
| `tensorrt`          | `.engine`                                         | Ultralytics `YOLO.predict()`, GPU 0; có warmup | Có; tracker khởi tạo với `cuda:0` |

Với ONNX, `[model] onnx-provider = auto` ưu tiên DirectML rồi CUDA theo provider có sẵn. Nếu không có GPU provider phù hợp, code báo lỗi; không tự chuyển thành backend chỉ chạy CPU. Session có thêm `CPUExecutionProvider` để hỗ trợ fallback cho phép toán. Provider thực sự được kích hoạt được in trong log `[ONNX] Active provider`.

Với ONNX và OpenVINO, luồng xử lý là:

```text
Frame BGR gốc
  → crop ROI nếu bật
  → letterbox: resize giữ tỷ lệ + thêm viền màu 114
  → BGR sang RGB, float32 / 255, tensor [1, 3, H, W]
  → runtime chạy model
  → đọc output, lọc CONF, NMS nếu là output dạng raw
  → bỏ padding, khôi phục tọa độ trong crop, cộng offset ROI về ảnh gốc
  → ObjectTracker nếu bật
  → danh sách detection
```

`Postprocessor` nhận output end-to-end `[N, 6]`/dạng chuyển vị hoặc output raw chứa box `cx, cy, w, h` và điểm class. Output end-to-end được lọc confidence, không chạy thêm NMS. Với dạng raw, code lấy class có điểm cao nhất rồi dùng `cv2.dnn.NMSBoxes`; bước NMS này không tách riêng theo class.

Kích thước input cố định của model ONNX/OpenVINO được ưu tiên hơn `IMGSZ`. Với kích thước động, ONNX dùng `IMGSZ` làm giá trị thay thế cho chiều động; OpenVINO reshape về `[1, 3, IMGSZ, IMGSZ]`. TensorRT dùng luồng tiền/hậu xử lý của Ultralytics.

Quy ước dữ liệu tại ranh giới backend:

```python
# Detection chưa có ID hoặc tracking tắt:
(x1, y1, x2, y2, confidence, class_id)

# Detection đã được tracker gán ID:
(x1, y1, x2, y2, confidence, class_id, track_id)
```

Tọa độ thuộc ảnh đầu vào gốc, không thuộc ảnh đã resize để hiển thị. Một kết quả có thể chứa đồng thời tuple 6 phần tử và 7 phần tử: detection chưa được xác nhận vẫn được giữ để vẽ box, nhưng chưa có trail.

## 7. Gán ID và BoT-SORT tùy biến

[ObjectTracker](src/tracking/object_tracker.py) đọc YAML từ `TRACKING_MODEL`; tên như `customtrack.yaml` được tìm thêm trong `data/tracking/`. Nó chọn tracker qua `TRACKER_MAP` của Ultralytics và chuyển kết quả về quy ước tuple ở trên.

Thư mục hiện có cấu hình BoT-SORT, ByteTrack, OC-SORT, DeepOC-SORT, FastTrack và TrackTrack. Khả năng dùng từng loại phụ thuộc `TRACKER_MAP` trong bản Ultralytics đang cài. Các phần mở rộng dưới đây chỉ áp dụng cho BoT-SORT tùy biến được chọn khi bật `PYRLK` hoặc `distance_association_enabled`.

### Các bước liên kết quan sát

1. Tách detection theo ngưỡng confidence cao/thấp. Dự đoán vị trí track bằng mô hình chuyển động và áp dụng cơ chế bù chuyển động tương ứng.
2. Ghép nhóm confidence cao với các track đang theo dõi/mất dấu bằng cơ chế BoT-SORT, có xét ReID nếu cấu hình bật. Code tùy biến chặn ghép khác class, giúp tránh nhầm người lái với xe máy khi box chồng nhau.
3. Với các cặp còn thiếu, thử ghép theo khoảng cách nếu bật `distance_association_enabled`.
4. Thử cứu các track đang hoạt động bằng detection confidence thấp; nhánh tùy biến cũng có fallback khoảng cách. Track chưa xác nhận được thử ghép bằng IoU rồi khoảng cách.
5. Tạo track mới, cập nhật các nhóm active/lost/removed và loại trùng theo class. Detection chưa có ID vẫn được trả về dưới dạng tuple 6 phần tử.

**Ngưỡng detector được áp dụng trước ngưỡng tracker.** Ví dụ `CONF=0.35` thì detection có confidence 0.15 đã bị loại trước khi tới tracker, dù YAML đặt `track_low_thresh=0.05`. Muốn đánh giá hiệu quả cứu track bằng detection yếu cần xét cả hai tầng lọc.

### Các tham số trong `customtrack.yaml`

`class_box_scales: {0: 1.2}` nới chiều rộng và chiều cao box person thêm 20%, giữ nguyên tâm, trước khi đưa vào tracker. Đặt `display_scaled_boxes: True` để vẽ box đã nới (kể cả detection chưa có ID); `False` giữ box hiển thị gốc. Box hiển thị được giới hạn trong ảnh; các class khác giữ kích thước cũ. Đặt `0: 1.0` để tắt. Đây là nới hình học phục vụ liên kết, không tăng chi tiết ảnh hoặc confidence. Nới quá lớn có thể tăng ghép nhầm giữa người gần nhau; crop ReID/PyrLK trong tracker cũng có thể chứa thêm nền.

Các giá trị dưới đây là nội dung file YAML hiện tại, không phải mặc định chung của mọi tracker:

| Tham số                                                                 | Giá trị                            | Tác dụng                                                                               |
| ------------------------------------------------------------------------ | ------------------------------------ | ---------------------------------------------------------------------------------------- |
| `tracker_type`                                                         | `botsort`                          | Chọn BoT-SORT                                                                           |
| `track_high_thresh` / `track_low_thresh`                             | `0.2` / `0.05`                   | Chia nhóm detection confidence cao/thấp                                                |
| `new_track_thresh`                                                     | `0.2`                              | Ngưỡng confidence khởi tạo track                                                     |
| `track_buffer`                                                         | `60`                               | Bộ đệm giữ track lost; thực tế phụ thuộc cách tracker tính số update          |
| `match_thresh`                                                         | `0.85`                             | Ngưỡng **cost** ghép chính; không phải yêu cầu IoU ≥ 0.85                 |
| `fuse_score`                                                           | `False`                            | Không trộn confidence vào cost theo tùy chọn này                                   |
| `with_reid`, `model`                                                 | `True`, `auto`                   | Bật ReID; model cụ thể do Ultralytics giải quyết                                    |
| `proximity_thresh` / `appearance_thresh`                             | `0.5` / `0.5`                    | Điều kiện không gian/ngoại hình cho nhánh ReID                                    |
| `first_hit_thresholds`                                                 | person `0.35`, motorcycle `0.35` | Cho phép kích hoạt ID ngay ở lần quan sát đầu nếu track mới đạt điều kiện |
| `distance_association_enabled`                                         | `True`                             | Bật fallback khoảng cách                                                              |
| `distance_max_normalized`                                              | `6.0`                              | Ngưỡng khoảng cách theo đường chéo box detection                                 |
| `distance_max_displacement_px`                                         | `400.0`                            | Trần dịch chuyển thông thường, theo pixel ảnh gốc                                |
| `distance_gate_growth_per_missed_frame` / `distance_max_gate_growth` | `0.25` / `2.0`                   | Nới cổng ghép theo số update bị lỡ, có giới hạn                                 |
| `distance_max_velocity_error` / `distance_min_direction_cosine`      | `null` / `null`                  | Chưa bật cổng bổ sung về vận tốc/hướng                                          |
| `distance_association_debug`                                           | `False`                            | Bật để xem log các lần fallback ghép                                               |
| `long_jump_classes`                                                    | `[0, 2, 3, 5, 7]`                  | Kiểm tra crop cho người, ô tô, xe máy, bus, truck khi nhảy xa                     |

Cổng khoảng cách thông thường được tính từ tâm track dự đoán tới tâm detection:

```text
growth = min(1 + missed_updates × 0.25, 2.0)
gate_px = min(6.0 × growth × đường_chéo_box_detection, 400.0)
```

Các cặp cùng class, qua cổng được ghép bằng bài toán tối ưu chi phí. Chi phí dùng bình phương tỷ lệ khoảng cách/cổng để phân biệt các phương án khi nhiều xe gần nhau.

Nếu cặp vượt cổng thông thường, nhánh long jump có thể xét thêm crop ảnh xám đã resize. Nó yêu cầu quan sát gần đây, tỷ lệ kích thước hợp lệ, khoảng cách trong 35% đường chéo frame, độ tương đồng template ít nhất `0.88`, cùng biên phân biệt `0.08` so với ứng viên cạnh tranh. Vì có nhánh này, `400 px` không phải trần tuyệt đối cho mọi liên kết. So khớp crop này là một bước riêng với ReID của BoT-SORT.

### PyrLK: theo dõi chuyển động cục bộ giữa hai lần YOLO

Khi `PYRLK=True`, `ObjectTracker` dùng `_PerObjectPyrLKBoTSORT` và ép `gmc_method="none"`, dù YAML đang ghi `sparseOptFlow`. PyrLK chỉ hỗ trợ `tracker_type: botsort` và yêu cầu bật tracking.

- Capture lưu tối đa 12 ảnh xám gần nhất trong `flow_frames`.
- Inference tìm các ảnh trung gian giữa lần suy luận trước và frame hiện tại. Chỉ truyền chuỗi này khi đầy đủ, liên tiếp; nếu thiếu vì vượt bộ đệm thì không truyền chuỗi trung gian.
- Tracker lấy các điểm đặc trưng bên trong box, theo dõi bằng Lucas–Kanade dạng pyramid, kiểm tra xuôi/ngược và ước lượng biến đổi bằng RANSAC. Kết quả giúp cập nhật tâm/kích thước box trước khi ghép với detection mới.
- Ảnh trung gian chỉ phục vụ optical flow; không chạy thêm YOLO, không sinh thêm kết quả detection/trail cho từng ảnh đó.

GMC của BoT-SORT xử lý chuyển động toàn cục; PyrLK tùy biến theo dõi điểm của từng đối tượng. Trạng thái ReID vẫn do YAML điều khiển khi dùng PyrLK.

## 8. Vẽ đường di chuyển và vòng đời trail

[Drawer](src/visualization/drawer.py) vẽ box, nhãn `ID | Class: confidence` và đường đi. Màu được xác định theo **class**, nên nhiều ID cùng class có thể có cùng màu. [TrailManager](src/visualization/trail_manager.py) quản lý lịch sử điểm theo `(track_id, generation)` để tránh nối nhầm các vòng đời.

Điểm đường đi là **tâm bounding box**. Mỗi trail dùng `deque(maxlen=...)`, tự bỏ điểm cũ khi đạt giới hạn. Khi dịch chuyển nhỏ, hệ thống bỏ bớt điểm; adaptive sampling điều chỉnh ngưỡng theo tốc độ quan sát. Với khoảng nhảy lớn, có thể thêm tối đa 8 bước nội suy trong một lần cập nhật để đường vẽ đều hơn. Đây là nội suy hình học phục vụ hiển thị.

Các tình huống chính:

| Tình huống                                                                | Xử lý                                                                                                                        |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Cùng ID và class tiếp tục xuất hiện                                   | Cập nhật trail hiện tại                                                                                                    |
| Mất ID tạm thời                                                          | Giữ trail tới giới hạn `TRACKING_TRAIL_LOST_RETENTION_FRAMES`                                                            |
| Box nằm hoàn toàn ngoài vùng ảnh cộng margin nhiều lần liên tiếp | Xác nhận thoát và xóa các trail của ID                                                                                  |
| Đối tượng đi ra gần biên rồi mất dấu đủ số update xác nhận   | Có thể xác nhận thoát theo hướng chuyển động, kể cả box bị clip ở biên                                          |
| Class thay đổi thoáng qua                                                | Chờ đủ số quan sát liên tiếp; không nối thêm điểm sai class                                                        |
| Class mới được xác nhận                                               | Luôn tạo generation mới; `ALLOW_CLASS_CHANGE=False` bỏ đoạn cũ, `True` giữ đoạn cũ riêng tới khi được dọn |
| ID được tái sử dụng sau khi trail đã bị dọn                       | Bắt đầu generation mới                                                                                                     |

**Giữ ID và giữ trail là hai cơ chế độc lập.** Tracker có thể còn nhớ ID trong `track_buffer`, nhưng đường cũ đã bị xóa sau 3 kết quả suy luận không thấy ID. Khi ID đó trở lại, nó có thể tiếp tục dùng cùng số ID nhưng bắt đầu trail mới.

Với 5 lần suy luận/giây, 3 kết quả liên tiếp tương ứng khoảng 0.6 giây nếu xử lý đều. Các tùy chọn hậu tố `FRAMES` của trail đếm lần cập nhật suy luận, không đếm frame camera hoặc frame màn hình; khi pipeline chậm thì thời gian thực sẽ dài hơn.

## 9. Cấu hình và chạy ứng dụng

Chạy lệnh từ thư mục gốc dự án để các đường dẫn model tương đối được giải quyết đúng. Tạo môi trường Python và cài dependency, ví dụ trong PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Trên Linux, dùng Python của môi trường ảo để cài dependency.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Nếu dùng camera, đặt `RTSP_URL` trong `.env`. Chỉnh các mục tương ứng trong [configs/config.conf](configs/config.conf). Ví dụ với ONNX DirectML trên Windows:

```ini
[rtsp]
enabled = true
transport = tcp

[mp4]
enabled = false

[model]
folder = models
backend = onnx
name = yolo26n.onnx
onnx-provider = directml
```

Trên Linux, đặt `onnx-provider = auto` hoặc `cuda`. Để dùng OpenVINO, chọn `backend = openvino` và tên model `.xml`. Để dùng TensorRT, chọn `backend = tensorrt` và tên model `.engine`.

Để chạy video có sẵn với `main.py`, chỉnh mục `[mp4]`:

```ini
[mp4]
enabled = true
path = data/video/input.mp4
output-path = data/video/output.mp4
```

Đường dẫn MP4 tương đối được tính từ thư mục gốc dự án. Đường dẫn thư mục model tương đối được tính từ thư mục chạy lệnh. Để bỏ qua ghi video, để trống `output-path`. Các tùy chọn vẽ đường di chuyển nằm trong `[tracking.trail]`.

Khởi động:

```powershell
.\.venv\Scripts\python.exe main.py
```

Cửa sổ mặc định mở toàn màn hình. Nhấn `f`/`F` để đổi chế độ; `q` hoặc `Esc` để thoát. `width` và `height` trong mục `[screen]` điều khiển canvas hiển thị, không thay đổi độ phân giải ảnh đưa vào tracker. Log terminal in thông tin backend, trạng thái nguồn, active/lost tracks và tài nguyên hệ thống khoảng mỗi giây. Monitor dùng `psutil`; nếu NVML không khả dụng thì vẫn giám sát CPU/RAM.

Overlay hiện dùng nhãn `CUDA GPU` cho mọi ONNX và nhãn `RTSP` cho trạng thái nguồn ngay cả ở chế độ MP4. Khi xác định provider/nguồn thực tế, đối chiếu log khởi tạo và cấu hình.

## 10. Công cụ và kiểm thử

| File                                                    | Công dụng                                                                                                                                        |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| [tools/record_rtsp_video.py](tools/record_rtsp_video.py) | Ghi RTSP qua FFmpeg CLI, transport TCP, FPS lấy từ `[display] fps`; mặc định lưu `data/video/`                                             |
| [tools/test_trackers.py](tools/test_trackers.py)         | Chạy so sánh các YAML tracker trên video, xuất lưới tối đa 3×3 hoặc từng video, kèm tổng hợp JSON/CSV trong `data/tracker_tests/` |
| [tools/profile_pipeline.py](tools/profile_pipeline.py)   | Đo OpenVINO trên video local: lấy frame, tiền xử lý, inference, hậu xử lý, tracking và vẽ; có warmup và thống kê latency            |
| [tools/export_openvino.py](tools/export_openvino.py)     | Export `models/yolo26n.pt` sang OpenVINO, hiện đặt `imgsz=320`, `half=False`                                                              |
| [tests/test_rtsp.py](tests/test_rtsp.py)                 | Chẩn đoán kết nối RTSP theo `Settings`; cần nguồn thật                                                                                   |
| [tools/check_rtsp.py](tools/check_rtsp.py)               | Script chẩn đoán riêng, hiện dùng URL cố định trong file, không đọc `RTSP_URL` từ `.env`                                          |

Ví dụ lệnh công cụ, sau khi thay đường dẫn bằng file có thật:

```powershell
# Yêu cầu ffmpeg có trong PATH
.\.venv\Scripts\python.exe tools/record_rtsp_video.py --duration 60 --output data/video/sample.mp4

# Tool so sánh dùng Ultralytics YOLO trực tiếp; ví dụ chọn model .pt
.\.venv\Scripts\python.exe tools/test_trackers.py data/video/sample.mp4 --model models/yolo26n.pt --tracker customtrack --tracker bytetrack

# Đặt backend = openvino trong mục [model]
.\.venv\Scripts\python.exe tools/profile_pipeline.py --video data/video/sample.mp4 --warmup 20 --iterations 100
```

Các test trong `tests/` bao phủ factory, backend, đọc/ghi MP4, tracking, PyrLK và vòng đời trail. Các file dùng cả `unittest` và hàm test kiểu pytest. Để chạy nhóm tự động, cài thêm `pytest` nếu môi trường chưa có; ví dụ chỉ chọn các file dưới đây để tránh gọi bài chẩn đoán RTSP thật:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_inference_factory.py tests/test_onnx_backend.py tests/test_openvino_backend.py tests/test_mp4_reader.py tests/test_record_rtsp_video.py tests/test_tracker.py tests/test_drawer.py tests/test_roi.py
```

Tool so sánh tracker/profile chạy theo vòng lặp riêng, không chịu giới hạn `[detection] fps` của `InferenceWorker`. Vì vậy số FPS benchmark không đồng nghĩa FPS hiển thị hoặc FPS camera trong ứng dụng chính.

## 11. Crop vùng đường và thử A/B

### Kích thước model thực tế

Hai model hiện có trong dự án khác nhau về input:

| Model | Input trong file | Hành vi |
| --- | --- | --- |
| `models/yolo26n.onnx` | `[batch, 3, height, width]`, có trục động | Với `[detection] image-size = 640`, backend chuẩn bị input `640×640` |
| `models/yolo26n_openvino_model/yolo26n.xml` | `[1, 3, 320, 320]`, cố định | Vẫn nhận `320×320` khi `[detection] image-size = 640`; muốn input lớn hơn cần model phù hợp |

ONNX in kích thước tensor thực sự dùng vào log `[ONNX] Input`; OpenVINO in `input=...`. Không thể suy ra kích thước input chỉ từ tên model hoặc giá trị `image-size`.

### Bật crop trong ứng dụng

[InferenceROI](src/inference/roi.py) cắt hình chữ nhật **trước khi resize vào detector**. Nó dùng tọa độ chuẩn hóa theo ảnh gốc, với góc trái trên `(0, 0)` và góc phải dưới `(1, 1)`:

```ini
[roi]
enabled = true
# Ví dụ minh họa: trái 0%, trên 33%, phải 90%, dưới 100%.
# Chọn lại theo camera thực tế, giữ cả đoạn đường có xe ở xa.
box = 0,0.33,0.9,1
```

Điều kiện hợp lệ là `0 <= x1 < x2 <= 1` và `0 <= y1 < y2 <= 1`. Mặc định `enabled = false` và `box = 0,0,1,1`, nên ứng dụng tiếp tục nhận diện toàn khung cho tới khi được cấu hình.

Detection từ crop được cộng offset về ảnh gốc **trước tracking** trên cả ONNX, OpenVINO và TensorRT. Tracker, ReID, PyrLK và ảnh xám trung gian vẫn làm việc trong hệ tọa độ ảnh gốc; display và MP4 tiếp tục hiển thị toàn khung. Vùng ngoài ROI không được detector quan sát, nên các đối tượng rời ROI sẽ mất detection dù vẫn còn trong ảnh. Bộ đếm trail vẫn tuân theo các quy tắc mất dấu đã mô tả ở trên.

Crop giúp đối tượng chiếm nhiều pixel hơn trong tensor khi nó làm tăng tỷ lệ resize. Mức tăng bị giới hạn bởi chiều đang quyết định letterbox: chỉ cắt phần trên/dưới có thể không phóng to xe nếu chiều rộng ảnh vẫn quyết định tỷ lệ. Tool A/B ghi `object_pixel_scale_gain` để kiểm tra điều này. Crop không khôi phục chi tiết vốn không tồn tại trong ảnh gốc và có thể cắt mất đối tượng ở biên ROI.

### Thử trên cùng clip

Chọn vùng đường bằng chuột trên frame đầu, bao trọn phần đường còn nhìn thấy, rồi nhấn Enter/Space để xác nhận. Esc hủy chọn:

```powershell
.\.venv\Scripts\python.exe tools/compare_roi.py data/video/rtsp_20261127_133309.mp4 --select-roi --stride 5 --max-frames 150
```

Tool in `ROI_BOX=...`. Dùng tọa độ đó cho khóa `box` trong mục `[roi]` để áp dụng vào ứng dụng chính. Có thể truyền tọa độ trực tiếp để lặp lại thí nghiệm:

```powershell
.\.venv\Scripts\python.exe tools/compare_roi.py data/video/rtsp_20261127_133309.mp4 --roi 0 0.33 0.9 1 --stride 5 --max-frames 150
```

Nếu không truyền `--roi`/`--select-roi`, tool đọc khóa `box` trong mục `[roi]`. Nó từ chối ROI toàn khung để tránh tạo phép so sánh hai nhánh giống nhau. Mỗi lần chạy tạo thư mục mới trong `data/roi_ab/`, chứa:

- `comparison.mp4`: toàn khung bên trái, crop bên phải; cả hai vẽ trên ảnh gốc, có viền ROI và số detection trong ROI.
- `summary.json`: model, backend, input thực tế của ONNX/OpenVINO, hệ số phóng đại đối tượng, cấu hình, latency trung bình/p95, số detection theo class và số frame có detection trong ROI.
- `detections.jsonl`: tọa độ, confidence, class, thời gian xử lý của cả hai nhánh theo từng frame nguồn, để kiểm tra lại các trường hợp khác nhau.

Cả hai nhánh dùng **cùng một model đã nạp, cùng frame nguồn, cùng CONF/IOU và cùng kích thước input**. Tool tắt tracking/PyrLK để so sánh detector, warmup trước khi đo và luân phiên thứ tự chạy hai nhánh. `--stride 5` nghĩa là so sánh mỗi frame thứ 5; `--max-frames` là số cặp tối đa, không phải số frame nguồn đã đọc. Video kết quả được ghi ở FPS nguồn chia cho stride.

Mặc định thống kê các class COCO `[2, 3, 5, 7]`: car, motorcycle, bus, truck. Dùng `--classes 0 2 3 5 7` nếu cần thêm person. Khi tính thống kê cho cả hai nhánh, chỉ lấy detection có **tâm box nằm trong cùng ROI**, để số đối tượng ngoài vùng crop không làm lệch so sánh. Số detection là tổng quan sát qua nhiều frame, không phải số xe duy nhất; nhiều detection hơn hoặc confidence cao hơn chưa đủ để kết luận chính xác hơn. Xem video, tập trung xe xa, box sai/thiếu và đối tượng sát biên; cần nhãn chuẩn nếu muốn tính precision/recall.

Để thử OpenVINO hiện có, ghi đè cả backend lẫn model trong lệnh:

```powershell
.\.venv\Scripts\python.exe tools/compare_roi.py data/video/rtsp_20261127_133309.mp4 --roi 0 0.33 0.9 1 --backend openvino --model models/yolo26n_openvino_model/yolo26n.xml
```

Để thử input lớn hơn trên ONNX động hiện tại, lặp lại lệnh ONNX với cùng ROI và thêm `--imgsz 960`; so sánh cả chất lượng lẫn latency. Thay đổi này chỉ áp dụng cho tiến trình A/B. Với model cố định, hãy dùng model export ở kích thước muốn thử. Tool chưa báo kích thước tensor thực tế của TensorRT trong JSON; trường đó là `null`.

Các test ROI có thể chạy riêng bằng `unittest`, không cần pytest:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_roi.py -v
```

## 12. Điểm mở rộng và giới hạn hiện tại

- **Thêm backend:** triển khai `BaseInference.predict()`, trả tuple 6/7 phần tử đúng quy ước, đăng ký trong factory và bổ sung validate ở `Settings`. Nếu hỗ trợ PyrLK cần nhận và chuyển tiếp `intermediate_frames` như các backend hiện tại.
- **Thêm nguồn video:** triển khai reader có `start()`/`stop()`, công bố frame qua `SharedData.publish_frame()` và thêm cách chọn nguồn trong pipeline/settings.
- **Đổi cách giữ ID:** chỉnh `ObjectTracker` và YAML. Cơ chế ghép, ReID, khoảng cách và optical flow nằm tại đây.
- **Đổi cách giữ/vẽ đường đi:** chỉnh `TrailManager` và `Drawer`. `[tracking.trail] allow-class-change` chỉ điều khiển lịch sử hiển thị, không thay đổi quy tắc ghép class của tracker.
- Pipeline `main.py` hiện xử lý một nguồn video và một model trong một tiến trình; chưa có tầng HTTP/API, lưu sự kiện vào database, đếm qua vạch hoặc đồng bộ ID giữa nhiều camera. `cameras.json` không được luồng khởi động này đọc.
- Mất kết nối RTSP không tự reset tracker hoặc xóa frame/trail cũ. Trong lúc reconnect, cửa sổ có thể tiếp tục hiển thị kết quả cũ với trạng thái mất kết nối; khi nguồn trở lại, tracker vẫn giữ trạng thái trước đó.
- Thiết kế ưu tiên frame mới phù hợp theo dõi trực tiếp. Nếu cần xuất kết quả đúng từng frame, phân tích hết video hoặc bảo đảm xử lý tới frame cuối, cần một luồng xử lý tuần tự có đồng bộ thay cho cơ chế ghi đè hiện tại.
