# TrafficDetection

Hai pipeline nhận diện và tracking phương tiện từ RTSP hoặc video file. Python dùng ONNX Runtime và BoT-SORT. NVIDIA DeepStream dùng TensorRT và NvDCF trong Docker. Cả hai dùng YOLO26 end-to-end, batch 1, input 640×640, ngưỡng mặc định 0.25 và lớp COCO 1, 2, 3, 5, 7.

## Chuẩn bị

- Đặt `RTSP_URL` trong `.env` theo các biến ở `.env.example`. Ứng dụng đọc biến lúc chạy và ghi nguồn trực tiếp là `RTSP` trong báo cáo.
- Model mặc định là `models/yolo26-opset17/yolo26n.onnx`. Dùng `--model /path/to/yolo26n.onnx` hoặc `YOLO_MODEL` để đổi đường dẫn. Benchmark truyền cùng một file model cho hai pipeline và kiểm tra SHA-256.
- Dùng Python 3.11 trên Linux x86_64. Cài PyTorch CPU cho tracker trước khi cài các dependency chung. Mỗi virtual environment dùng đúng một gói ONNX Runtime.

### Python CPU

```bash
python3.11 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt 'onnxruntime>=1.18,<2'
python main.py --source rtsp --provider cpu
```

### Python CUDA trên GTX 1070 Ti

```bash
python3.11 -m venv .venv-cuda
source .venv-cuda/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cuda.txt
traffic_cuda_libs=$(python -c 'import pathlib, site; print(":".join(str(p) for d in site.getsitepackages() for p in pathlib.Path(d).glob("nvidia/*/lib")))')
export LD_LIBRARY_PATH="${traffic_cuda_libs}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python main.py --source rtsp --provider cuda
```

`--provider auto` cho phép dùng CPU nếu probe CUDA lúc khởi động thất bại. Chế độ `cuda` yêu cầu profile xác nhận có phép toán chạy trên CUDA. Với file, dùng `--clip /path/to/clip.mp4`. Thêm `--headless --duration 10` để chạy tự động. Cửa sổ Python hỗ trợ phím `q` hoặc Escape. Cả hai pipeline nhận SIGINT để dừng.

### DeepStream Docker

Cần Docker Compose có hỗ trợ `gpus`, NVIDIA Container Toolkit và GPU truy cập được từ container. Image dùng NVIDIA DeepStream 6.4/TensorRT 8.6 dành cho phép đo này. Trình chạy build engine FP32 với TF32 tắt trong `runs/engine-cache/`. CPU decode, kích thước frame gốc và engine thực tế được ghi trong kết quả.

```bash
docker compose --env-file .env.example build deepstream
python -m tools.deepstream --source rtsp --headless --duration 10
python -m tools.deepstream --clip /path/to/clip.mp4
```

Hiển thị DeepStream cần X11 hoặc XWayland với TrueColor và quyền của phiên hiện tại (`DISPLAY`, `XAUTHORITY` nếu có). Cửa sổ hỗ trợ `q` hoặc Escape. Chạy trình điều khiển Python trên host để đo CPU và RSS của PID pipeline bên trong container. Có thể chạy lệnh này từ môi trường Python CPU hoặc CUDA.

## Benchmark

```bash
python -m tools.record_rtsp_video --output runs/sample.mp4 --seconds 35
python -m tools.benchmark --clip runs/sample.mp4 --python-provider cuda --output runs/benchmark.xlsx
```

Thêm `--python-provider cpu` để đo CPU–TensorRT. Benchmark chạy tuần tự, warm-up 30 frame và đo 100 frame theo timestamp nguồn. Dùng `--frames` và `--warmup-frames` để đổi số frame. Tạo workbook khác với `--pace unlimited` để đo tốc độ xử lý file không bị giới hạn bởi FPS nguồn. Giữ ổ đĩa đủ chỗ cho image NVIDIA và lớp build.

Khi ghi lại clip hoặc chạy lại benchmark, chọn `--output` mới để giữ các kết quả trước.

Headless vẫn thực hiện vẽ box, trail và overlay. Các chỉ số latency bắt đầu sau khi frame decode được phát theo pacing. Tổng latency kết thúc ở ảnh có overlay sẵn sàng, trước khi hiển thị. Python đo thời gian đọc/chờ/decode bằng một khoảng riêng. DeepStream ghi upload/mux và nhóm preprocess–inference–postprocess trong `nvinfer`; nguồn và decode bất đồng bộ không có số riêng. Báo cáo phân biệt FPS nguồn và FPS xử lý, giải thích biên đo và chỉ tính delta khi frame/timestamp đầu vào khớp.

Workbook gồm `RunConfig`, `Resources`, `Latency` và `Comparison`. CPU tiến trình có thể vượt 100% khi sử dụng nhiều lõi. RAM RSS tính theo MB thập phân. GPU utilization đo trên toàn thiết bị; VRAM có cả hai phạm vi theo thiết bị và theo PID. Tệp raw theo frame và mỗi giây nằm trong thư mục lượt chạy được in cùng đường dẫn workbook. Khi một pipeline không đo được, workbook giữ số liệu còn lại và dùng `N/A` cho chênh lệch.

```bash
python -m unittest discover -s tests -v
```

Kết quả kiểm tra trên máy đích được cập nhật trong [PLAN.md](PLAN.md).
