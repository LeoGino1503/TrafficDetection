# Hai pipeline nhận diện và tracking phương tiện

Triển khai mới trên `main`. Model, video, engine và cấu hình người dùng hiện có được giữ tại chỗ. Engine dùng trong benchmark được build mới từ ONNX opset 17, batch 1, FP32 với TF32 tắt.

| Giai đoạn | Trạng thái | Nghiệm thu |
|---|---|---|
| 1. Python / ONNX Runtime | Xong | CPU và CUDA chạy file, CPU chạy RTSP; CUDA profile xác nhận thực thi GPU. Kiểm thử box, ID, trail và overlay đạt. |
| 2. DeepStream / Docker | Xong | TensorRT/NvDCF xử lý file và RTSP. Clip QA có 20 detection metadata và 18 lần gán ID. Cửa sổ X11 hiển thị 35 frame có overlay và tự thoát. |
| 3. Benchmark / Excel | Xong | Ba lượt cuối dùng cùng image bàn giao. Cùng frame và timestamp trong mỗi cặp chạy. Workbook đã được mở lại và đối chiếu với dữ liệu thô. |

## Máy và ba phép thử độc lập

- Ubuntu 26.04.1 x86_64, Intel Core i7-8700, GTX 1070 Ti 8 GiB, driver 580.178.04, Docker 29.1.3 và Compose 2.40.3. Container truy cập GPU qua NVIDIA Container Toolkit.
- **RTSP đạt.** Đã đọc một frame **2560×1920** và chạy `python main.py --source rtsp --provider cpu --headless --duration 5 --run-dir runs/python-rtsp-smoke` với 126 frame. Ghi clip H.264 thô 1.051 frame ở khoảng 30 FPS bằng `python -m tools.record_rtsp_video --output runs/sample.mp4 --seconds 35`.
- **ONNX CUDA đạt.** `python main.py --clip runs/vehicle-display-check.mp4 --provider cuda --headless --frames 1 --run-dir runs/python-cuda-compute-verified` chạy ORT GPU 1.18.0/CUDA 11.8/cuDNN 8, nhận diện một xe và profile ghi 290 sự kiện phép toán trên CUDA provider, loại sự kiện chép bộ nhớ. ORT GPU 1.20.2/cuDNN 9 từng lỗi Conv trên GPU này.
- **DeepStream metadata đạt.** Sau `docker compose --env-file .env.example build deepstream`, lệnh `python -m tools.deepstream --clip runs/vehicle-display-check.mp4 --headless --frames 20 --run-dir runs/deepstream-metadata-probe` tạo 20 detection metadata và 18 lần gán ID. `python -m tools.deepstream --source rtsp --headless --duration 5 --run-dir runs/deepstream-rtsp-verified` xử lý 153 frame với avdec_h264, DeepStream 6.4/TensorRT 8.6.1.6 và NvDCF.
- `python -m unittest discover -s tests -v` đạt 4 bài kiểm thử. Có kiểm thử letterbox trên frame không vuông, detection chưa có ID, hai ID có trail riêng, giới hạn/xóa trail, overlay đổi nội dung và xe đi xa đến mức hai box không giao nhau.
- Cửa sổ Python chạy 36 frame và cửa sổ DeepStream chạy 35 frame trong Xvfb, cả hai tự thoát. DeepStream hiển thị từ ảnh đã render bởi `nvdsosd` và không giữ buffer trong một GStreamer video sink X11 riêng. Preview QA nằm trong `runs/python-vehicle-display/` và `runs/deepstream-preview-verified/`.
- Python đã dừng sau giới hạn thử lại với nguồn RTSP không phản hồi. Log chỉ có thông báo đã lọc. Chưa mô phỏng ngắt camera vật lý trong lúc đang phát.

## Lệnh benchmark đã chạy

```bash
python -m tools.benchmark --clip runs/sample.mp4 --python-provider cuda --warmup-frames 90 --frames 300 --output runs/benchmark.xlsx
python -m tools.benchmark --clip runs/sample.mp4 --python-provider cuda --warmup-frames 90 --frames 300 --pace unlimited --output runs/benchmark-unlimited.xlsx
python -m tools.benchmark --clip runs/sample-5fps.mp4 --python-provider cuda --output runs/benchmark-5fps.xlsx
```

Các lượt đều chạy tuần tự với cùng clip trong từng lần so sánh. Clip 5 FPS tái mã hóa từ bản ghi gốc để tạo tải nguồn 5 FPS. Lượt đầu với clip này phát hiện offset 400 ms của MP4 có B-frame. Bản triển khai hiện tại chuẩn hóa PTS qua GstSegment trước khi đối chiếu.

| Workbook | Frame đo mỗi bên | FPS Python / DeepStream | p95 decode xong → overlay sẵn sàng, Python / DeepStream |
|---|---:|---:|---:|
| `runs/benchmark.xlsx` | 300 | 30,05 / 30,04 | 13,32 / 14,90 ms |
| `runs/benchmark-5fps.xlsx` | 100 | 5,04 / 5,05 | 43,79 / 15,96 ms |
| `runs/benchmark-unlimited.xlsx` | 300 | 51,21 / 157,73 | 13,59 / 15,42 ms |

Cả ba workbook có đủ `RunConfig`, `Resources`, `Latency`, `Comparison`. Đã mở lại và kiểm tra số mẫu, phạm vi, đơn vị ms, trung bình, p50/p95, công thức chênh lệch và giá trị cache. Các lượt dùng clip RTSP ban đêm có 0 detection. Box, ID, trail và overlay được nghiệm thu riêng trên clip QA có xe.
