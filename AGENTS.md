# Quy tắc dự án

- Đọc RTSP_URL khi chạy. Giữ URL, thông tin đăng nhập và stderr thô của thư viện nguồn khỏi log, báo cáo và lệnh mẫu.
- Cả hai pipeline dùng cùng ONNX, batch 1, ngưỡng và lớp phương tiện. Model end-to-end trả xyxy/confidence/class, không áp thêm NMS. Đưa box về tọa độ frame nguồn.
- Giữ box detection hợp lệ dù chưa có ID. Trail lấy giữa cạnh đáy, có giới hạn theo từng ID và bị xóa khi track hết hạn hoặc nguồn kết nối lại.
- Latency dùng đồng hồ monotonic, ghi ranh giới từng khoảng, đo tới khi kết quả sẵn sàng. Tách đọc/chờ/decode và pacing khỏi latency xử lý. Loại startup, build engine và warm-up khỏi kết quả ổn định.
- Ghi provider/precision thật, scope chỉ số và số mẫu. Thiếu số đo dùng N/A. Chỉ tính chênh lệch cho các lượt và khoảng đo tương đương.
