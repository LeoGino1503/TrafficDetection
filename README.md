# Streaming RTSP — kiến trúc và cơ chế hoạt động

Dự án Python đọc hình ảnh từ camera RTSP hoặc video MP4, chạy YOLO để phát hiện đối tượng, gán ID qua nhiều lần quan sát và vẽ đường di chuyển. Kết quả được hiển thị bằng OpenCV; chế độ MP4 có thể ghi thêm video kết quả.

## Chạy nhận diện YOLO26 với DeepStream

Service `deepstream` chạy trên máy Linux x86_64 có GPU NVIDIA, driver và NVIDIA Container Toolkit. Pipeline giải mã video bằng CPU, chạy YOLO26 FP32 qua TensorRT, rồi vẽ nhãn và hộp phát hiện. Khi bật ghi video, pipeline mã hóa H.264 bằng CPU và lưu MP4. [Thông tin môi trường DeepStream 6.4](https://docs.nvidia.com/metropolis/deepstream/DeepStream_6.4_Release_Notes.pdf)

Đặt video trong `data/video/`. Compose ánh xạ thư mục này thành `/videos` trong container. Lệnh sau chạy video mẫu hiện có và ghi kết quả vào `data/video/detected.mp4`.

```bash
DEEPSTREAM_INPUT=/videos/rtsp_20261127_133309.mp4 \
DEEPSTREAM_OUTPUT=/videos/detected.mp4 \
docker compose up --build --exit-code-from deepstream deepstream
```

Với camera, đặt `RTSP_URL` và `RTSP_TRANSPORT=tcp` (hoặc `udp`) trong `.env`, sau đó chạy:

```bash
DEEPSTREAM_SOURCE=rtsp DEEPSTREAM_OUTPUT=/videos/camera_yolo26.mp4 \
docker compose up --build --exit-code-from deepstream deepstream
```

Dừng bằng Ctrl+C để pipeline hoàn tất tệp MP4. Đặt `DEEPSTREAM_OUTPUT=` để chạy headless, bỏ qua ghi video. Chọn tên đầu ra mới cho mỗi lần ghi.

Pipeline ưu tiên engine `engines/yolo26n_fp32_opset17_1070ti.engine`. Khi cần build engine, DeepStream dùng `models/yolo26-opset17/yolo26n.onnx` với đầu ra FP32 `output0` dạng `[1, 300, 6]`. Trên GPU hoặc phiên bản TensorRT khác, chuyển engine cũ ra khỏi thư mục `engines/` để DeepStream build lại từ ONNX. Thư mục `engines/` cần quyền ghi khi build engine mới.

Điểm vào của ứng dụng là [main.py](main.py). Tài liệu này mô tả luồng `main.py → src/` theo mã nguồn hiện có. File `main copy.py` là một bản triển khai riêng và không được `main.py` gọi.

## 1. Sơ đồ tổng thể

```mermaid
flowchart TD
    ENV[".env + biến môi trường"] --> SETTINGS["Settings: đọc và kiểm tra cấu hình"]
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
    ANNOTATED -->|"MP4_OUTPUT_PATH, chế độ MP4"| OUTPUT["MP4Reader ghi video"]
    PM --> MON["SystemMonitor: CPU / RAM / NVIDIA GPU"]
```

Ứng dụng chạy trong **một tiến trình Python**, gồm main thread và bốn luồng nền: đọc nguồn, suy luận, vẽ, giám sát tài nguyên. Các bước trao đổi dữ liệu trong RAM qua `SharedData` và `threading.Lock`.

## 2. Cấu trúc mã nguồn

```text
.
├── main.py                         # Khởi động ứng dụng
├── .env.example                    # Cấu hình mẫu để tạo .env
├── requirements.txt                # Thư viện Python
├── src/
│   ├── configs/settings.py         # Đọc .env, tạo Settings, validate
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

1. `main()` tạo `Settings`. Lớp này đọc `.env` ở thư mục gốc, ghép đường dẫn model và kiểm tra backend, file model, nguồn video, FPS cùng các tùy chọn tracking. Biến môi trường đã tồn tại được ưu tiên hơn giá trị trong `.env` theo cách gọi `load_dotenv()` hiện tại.
2. `PipelineManager` tạo `SharedData`, model qua `InferenceFactory`, reader, worker, display và monitor. Model được khởi tạo trước khi các luồng xử lý bắt đầu.
3. Nếu `MP4_ENABLED=true`, pipeline chọn `MP4Reader`, kể cả khi RTSP cũng được bật. Nếu MP4 tắt, nguồn hợp lệ còn lại là RTSP.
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

Ví dụ: camera phát 25 FPS, `INFERENCE_FPS=5`, `DISPLAY_FPS=30`. Khi đủ năng lực xử lý, model chạy khoảng 5 lần/giây và bỏ qua nhiều frame nguồn. Display có thể làm mới cửa sổ khoảng 30 lần/giây, nhưng thường lặp lại cùng một ảnh đã vẽ. Nó ưu tiên `drawn_frame`; chỉ dùng frame đầu vào khi chưa có ảnh đã vẽ. Việc tăng `DISPLAY_FPS` vì vậy không tạo thêm kết quả nhận diện hoặc nội suy chuyển động.

`INFERENCE_FPS` là giới hạn tốc độ bắt đầu suy luận. Nếu mỗi lần `predict()` tốn 300 ms thì đặt 10 FPS vẫn không giúp đạt 10 lần/giây. `inference_ms` bao gồm tiền xử lý, model, hậu xử lý và tracking nằm trong `predict()`; không bao gồm vẽ hay hiển thị.

`DrawWorker` chỉ vẽ khi thấy `result_id` mới. Nếu nhiều kết quả suy luận đến trước một lần vẽ, worker vẫn đưa các kết quả cũ trong `pending_trail_updates` vào `TrailManager`, rồi vẽ ảnh kết quả mới nhất. Vì vậy bộ đếm mất dấu của trail đi theo **kết quả suy luận**, không đi theo số lần refresh màn hình. Hàng đợi này hiện không đặt giới hạn độ dài; nếu khâu vẽ bị nghẽn kéo dài, nó có thể tích lũy dữ liệu.

## 5. Đọc RTSP và MP4

### RTSPReader

- Mở `cv2.VideoCapture` bằng backend FFmpeg. `RTSP_TRANSPORT` chọn `udp` hoặc `tcp`, mặc định `udp`.
- Đặt tùy chọn FFmpeg qua `OPENCV_FFMPEG_CAPTURE_OPTIONS` bằng `setdefault()`: nếu biến này đã tồn tại thì giá trị có sẵn được giữ nguyên.
- Yêu cầu timeout mở 10 giây, timeout đọc 5 giây và buffer capture bằng 1. Đây là các thiết lập yêu cầu; hiệu lực phụ thuộc OpenCV/FFmpeg. Nếu API không hỗ trợ tham số timeout, code thử cách mở không truyền chúng.
- Khi đọc lỗi, reader release kết nối, đặt `connected=False`, chờ 2 giây rồi thử lại. Frame đọc được sẽ đi qua `shared.publish_frame()`.

### MP4Reader

- Đọc theo FPS khai báo của video; nếu FPS không hợp lệ thì dùng `DISPLAY_FPS`. Sau mỗi frame có `sleep(1/fps)`, nên thời gian xử lý cộng thêm có thể khiến phát chậm hơn FPS danh nghĩa.
- Vẫn dùng cơ chế lấy frame mới nhất, nên MP4 trong pipeline chính cũng có thể bỏ qua frame khi suy luận chậm. Đây không phải chế độ phân tích tuần tự mọi frame.
- Đọc hết file sẽ đặt `running=False`; không tự lặp lại video và không có bước chờ xử lý hết các frame cuối.
- Nếu cấu hình `MP4_OUTPUT_PATH`, reader tạo writer `mp4v` theo FPS và kích thước video nguồn. Mỗi lần đọc, nó ghi `drawn_frame` mới nhất đang có; khi chưa có thì ghi ảnh gốc. Vì capture và inference chạy độc lập, ảnh ghi có thể lặp hoặc trễ so với frame vừa đọc, không bảo đảm detection khớp từng frame nguồn.
- Video ghi từ `drawn_frame` có box/trail nhưng không có overlay FPS/trạng thái do `Display` thêm sau đó. Writer hiện không sao chép âm thanh nguồn. `MP4_OUTPUT_PATH` chỉ được sử dụng ở chế độ MP4.

## 6. Suy luận YOLO và lựa chọn backend

[InferenceFactory](src/inference/inference_factory.py) chỉ import module backend được chọn. Các backend cùng trả về danh sách detection để phần còn lại của pipeline không cần biết model chạy bằng runtime nào.

| `INFERENCE_BACKEND` | File model                                          | Cách thực thi                                   | Tracking                                |
| --------------------- | --------------------------------------------------- | ------------------------------------------------- | --------------------------------------- |
| `onnx`              | `.onnx`                                           | ONNX Runtime, provider DirectML hoặc CUDA        | Có; tracker khởi tạo với device CPU |
| `openvino`          | `.xml`, kèm các file trọng số IR tương ứng | Compile trên CPU, ưu tiên latency, một stream | Có; tracker khởi tạo với device CPU |
| `tensorrt`          | `.engine`                                         | Ultralytics `YOLO.predict()`, GPU 0; có warmup | Có; tracker khởi tạo với `cuda:0` |

Với ONNX, `ONNX_PROVIDER=auto` ưu tiên DirectML rồi CUDA theo provider có sẵn. Nếu không có GPU provider phù hợp, code báo lỗi; không tự chuyển thành backend chỉ chạy CPU. Session có thêm `CPUExecutionProvider` để hỗ trợ fallback cho phép toán. Provider thực sự được kích hoạt được in trong log `[ONNX] Active provider`.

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

Nếu chưa có `.env`, sao chép `.env.example` thành `.env`, rồi điền nguồn video và model. Không chạy lệnh sao chép đè lên `.env` đang sử dụng.

`requirements.txt` cài ONNX Runtime DirectML trên Windows và ONNX Runtime CUDA trên Linux. Trên Linux, nếu `.env` đang đặt `ONNX_PROVIDER=directml`, đổi thành `ONNX_PROVIDER=auto` hoặc `ONNX_PROVIDER=cuda`. Backend ONNX CUDA dùng thư viện CUDA 12 và cuDNN 9 từ bản PyTorch CUDA tương thích. TensorRT cần runtime tương ứng. Một số gói, trong đó có Ultralytics, chưa khóa phiên bản nên cần lưu ý khả năng tương thích với các API nội bộ mà tracker tùy biến sử dụng.

Ví dụ cấu hình RTSP với ONNX DirectML:

```dotenv
RTSP_ENABLED=true
RTSP_URL=rtsp://username:password@camera-host:554/stream
RTSP_TRANSPORT=tcp
MP4_ENABLED=false

MODEL_FOLDER=models
INFERENCE_BACKEND=onnx
MODEL_NAME=yolo26n.onnx
ONNX_PROVIDER=directml
IMGSZ=640
CONF=0.35
IOU=0.45

INFERENCE_FPS=5
DISPLAY_FPS=5
TRACKING_ENABLED=True
TRACKING_MODEL=customtrack.yaml
PYRLK=True
TRACKING_TRAIL_ENABLED=True
```

Để chạy video có sẵn, thay phần nguồn bằng:

```dotenv
MP4_ENABLED=true
MP4_PATH=data/video/input.mp4
MP4_OUTPUT_PATH=data/video/output.mp4
```

`MP4_PATH` và `MP4_OUTPUT_PATH` tương đối được quy về thư mục gốc dự án. `MODEL_FOLDER` tương đối được hiểu theo thư mục chạy lệnh. Để không ghi video kết quả, bỏ giá trị `MP4_OUTPUT_PATH`.

Đổi backend bằng cách chỉnh đồng thời backend và tên model:

```dotenv
# OpenVINO CPU
INFERENCE_BACKEND=openvino
MODEL_NAME=yolo26n_openvino_model/yolo26n.xml
CPU_THREADS=4

# Hoặc TensorRT GPU: dùng hai dòng dưới thay cho hai dòng backend/model trên
# INFERENCE_BACKEND=tensorrt
# MODEL_NAME=your_model.engine
```

`MODEL_FORMAT` xuất hiện trong `.env.example` nhưng không được `Settings` đọc; backend và phần mở rộng `MODEL_NAME` mới quyết định cách nạp model. Cả ONNX, OpenVINO và TensorRT đều hỗ trợ tracking.

Các thiết lập trail dưới đây dùng giá trị từ `.env.example`, có thể khác mặc định khi không khai báo biến:

| Biến                                          | Giá trị mẫu | Ý nghĩa                                                       |
| ---------------------------------------------- | -------------- | --------------------------------------------------------------- |
| `TRACKING_TRAIL_ENABLED`                     | `True`       | Bật vẽ đường di chuyển                                    |
| `TRACKING_TRAIL_THICKNESS`                   | `2`          | Độ dày đường, pixel                                       |
| `TRACKING_TRAIL_MAX_POINTS`                  | `200`        | Số điểm tối đa mỗi đoạn trail                           |
| `TRACKING_TRAIL_MIN_POINT_DISTANCE`          | `5`          | Ngưỡng lấy mẫu điểm tối thiểu, pixel                    |
| `TRACKING_TRAIL_ADAPTIVE_SAMPLING`           | `True`       | Điều chỉnh lấy mẫu theo chuyển động                     |
| `TRACKING_TRAIL_MAX_SAMPLING_DISTANCE`       | `30`         | Tham số giới hạn khoảng lấy mẫu/nội suy                  |
| `TRACKING_TRAIL_SCREEN_MARGIN`               | `20`         | Biên ngoài ảnh để xét thoát                              |
| `TRACKING_TRAIL_OUTSIDE_CONFIRM_FRAMES`      | `3`          | Số update xác nhận ra khỏi ảnh                             |
| `TRACKING_TRAIL_LOST_RETENTION_FRAMES`       | `3`          | Số kết quả liên tiếp thiếu ID trước khi dọn trail      |
| `TRACKING_TRAIL_CLASS_CHANGE_CONFIRM_FRAMES` | `3`          | Số quan sát class mới liên tiếp để xác nhận            |
| `TRACKING_TRAIL_ALLOW_CLASS_CHANGE`          | `False`      | Có giữ đoạn cũ riêng khi xác nhận class mới hay không |

`TRACKING_TRAIL_LENGTH` là tùy chọn tương thích cũ: khi không có `TRACKING_TRAIL_MAX_POINTS`, nó được dùng làm giới hạn điểm. Nên đọc [Settings](src/configs/settings.py) để xem chính xác giá trị mặc định và điều kiện validate.

Khởi động:

```powershell
.\.venv\Scripts\python.exe main.py
```

Cửa sổ mặc định mở toàn màn hình. Nhấn `f`/`F` để đổi chế độ; `q` hoặc `Esc` để thoát. `SCREEN_WIDTH` và `SCREEN_HEIGHT` điều khiển canvas hiển thị, không thay đổi độ phân giải ảnh đưa vào tracker. Log terminal in thông tin backend, trạng thái nguồn, active/lost tracks và tài nguyên hệ thống khoảng mỗi giây. Monitor dùng `psutil`; nếu NVML không khả dụng thì vẫn giám sát CPU/RAM.

Overlay hiện dùng nhãn `CUDA GPU` cho mọi ONNX và nhãn `RTSP` cho trạng thái nguồn ngay cả ở chế độ MP4. Khi xác định provider/nguồn thực tế, đối chiếu log khởi tạo và cấu hình.

## 10. Công cụ và kiểm thử

| File                                                    | Công dụng                                                                                                                                        |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| [tools/record_rtsp_video.py](tools/record_rtsp_video.py) | Ghi RTSP qua FFmpeg CLI, transport TCP, FPS lấy từ `DISPLAY_FPS`; mặc định lưu `data/video/`                                             |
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

# Yêu cầu cấu hình INFERENCE_BACKEND=openvino
.\.venv\Scripts\python.exe tools/profile_pipeline.py --video data/video/sample.mp4 --warmup 20 --iterations 100
```

Các test trong `tests/` bao phủ factory, backend, đọc/ghi MP4, tracking, PyrLK và vòng đời trail. Các file dùng cả `unittest` và hàm test kiểu pytest. Để chạy nhóm tự động, cài thêm `pytest` nếu môi trường chưa có; ví dụ chỉ chọn các file dưới đây để tránh gọi bài chẩn đoán RTSP thật:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_inference_factory.py tests/test_onnx_backend.py tests/test_openvino_backend.py tests/test_mp4_reader.py tests/test_record_rtsp_video.py tests/test_tracker.py tests/test_drawer.py tests/test_roi.py
```

Tool so sánh tracker/profile chạy theo vòng lặp riêng, không chịu giới hạn `INFERENCE_FPS` của `InferenceWorker`. Vì vậy số FPS benchmark không đồng nghĩa FPS hiển thị hoặc FPS camera trong ứng dụng chính.

## 11. Crop vùng đường và thử A/B

### Kích thước model thực tế

Hai model hiện có trong dự án khác nhau về input:

| Model | Input trong file | Hành vi |
| --- | --- | --- |
| `models/yolo26n.onnx` | `[batch, 3, height, width]`, có trục động | Với `.env` hiện tại `IMGSZ=640`, backend chuẩn bị input `640×640` |
| `models/yolo26n_openvino_model/yolo26n.xml` | `[1, 3, 320, 320]`, cố định | Vẫn nhận `320×320` khi `.env` đặt `IMGSZ=640`; muốn input lớn hơn cần model phù hợp |

ONNX in kích thước tensor thực sự dùng vào log `[ONNX] Input`; OpenVINO in `input=...`. Không thể suy ra kích thước input chỉ từ tên model hoặc giá trị `.env`.

### Bật crop trong ứng dụng

[InferenceROI](src/inference/roi.py) cắt hình chữ nhật **trước khi resize vào detector**. Nó dùng tọa độ chuẩn hóa theo ảnh gốc, với góc trái trên `(0, 0)` và góc phải dưới `(1, 1)`:

```dotenv
ROI_ENABLED=true
# Ví dụ minh họa: trái 0%, trên 33%, phải 90%, dưới 100%.
# Chọn lại theo camera thực tế, giữ cả đoạn đường có xe ở xa.
ROI_BOX=0,0.33,0.9,1
```

Điều kiện hợp lệ là `0 <= x1 < x2 <= 1` và `0 <= y1 < y2 <= 1`. Mặc định `ROI_ENABLED=false`, `ROI_BOX=0,0,1,1`, nên ứng dụng tiếp tục nhận diện toàn khung cho tới khi được cấu hình.

Detection từ crop được cộng offset về ảnh gốc **trước tracking** trên cả ONNX, OpenVINO và TensorRT. Tracker, ReID, PyrLK và ảnh xám trung gian vẫn làm việc trong hệ tọa độ ảnh gốc; display và MP4 tiếp tục hiển thị toàn khung. Vùng ngoài ROI không được detector quan sát, nên các đối tượng rời ROI sẽ mất detection dù vẫn còn trong ảnh. Bộ đếm trail vẫn tuân theo các quy tắc mất dấu đã mô tả ở trên.

Crop giúp đối tượng chiếm nhiều pixel hơn trong tensor khi nó làm tăng tỷ lệ resize. Mức tăng bị giới hạn bởi chiều đang quyết định letterbox: chỉ cắt phần trên/dưới có thể không phóng to xe nếu chiều rộng ảnh vẫn quyết định tỷ lệ. Tool A/B ghi `object_pixel_scale_gain` để kiểm tra điều này. Crop không khôi phục chi tiết vốn không tồn tại trong ảnh gốc và có thể cắt mất đối tượng ở biên ROI.

### Thử trên cùng clip

Chọn vùng đường bằng chuột trên frame đầu, bao trọn phần đường còn nhìn thấy, rồi nhấn Enter/Space để xác nhận. Esc hủy chọn:

```powershell
.\.venv\Scripts\python.exe tools/compare_roi.py data/video/rtsp_20261127_133309.mp4 --select-roi --stride 5 --max-frames 150
```

Tool in `ROI_BOX=...` để sao chép vào `.env`. Nó chỉ thay biến môi trường trong tiến trình A/B, không sửa file `.env` và không tự bật crop cho ứng dụng chính. Có thể truyền tọa độ trực tiếp để lặp lại thí nghiệm:

```powershell
.\.venv\Scripts\python.exe tools/compare_roi.py data/video/rtsp_20261127_133309.mp4 --roi 0 0.33 0.9 1 --stride 5 --max-frames 150
```

Nếu không truyền `--roi`/`--select-roi`, tool đọc `ROI_BOX` đã cấu hình. Nó từ chối ROI toàn khung để tránh tạo phép so sánh hai nhánh giống nhau. Mỗi lần chạy tạo thư mục mới trong `data/roi_ab/`, chứa:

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
- **Đổi cách giữ/vẽ đường đi:** chỉnh `TrailManager` và `Drawer`. `TRACKING_TRAIL_ALLOW_CLASS_CHANGE` chỉ điều khiển lịch sử hiển thị, không thay đổi quy tắc ghép class của tracker.
- Pipeline `main.py` hiện xử lý một nguồn video và một model trong một tiến trình; chưa có tầng HTTP/API, lưu sự kiện vào database, đếm qua vạch hoặc đồng bộ ID giữa nhiều camera. `cameras.json` không được luồng khởi động này đọc.
- Mất kết nối RTSP không tự reset tracker hoặc xóa frame/trail cũ. Trong lúc reconnect, cửa sổ có thể tiếp tục hiển thị kết quả cũ với trạng thái mất kết nối; khi nguồn trở lại, tracker vẫn giữ trạng thái trước đó.
- Thiết kế ưu tiên frame mới phù hợp theo dõi trực tiếp. Nếu cần xuất kết quả đúng từng frame, phân tích hết video hoặc bảo đảm xử lý tới frame cuối, cần một luồng xử lý tuần tự có đồng bộ thay cho cơ chế ghi đè hiện tại.
