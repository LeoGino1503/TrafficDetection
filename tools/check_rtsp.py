
import cv2
import time

RTSP_URL = "rtsp://admin:admin123@webquanly.hue.gov.vn:5370/MCFECDB276F634854F3EF915E2E980C31"

cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("Khong the ket noi RTSP")
    exit()

width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))

codec = "".join(
    chr((fourcc >> (8 * i)) & 0xFF)
    for i in range(4)
)

print("========== RTSP INFO ==========")
print(f"Resolution : {width} x {height}")
print(f"FPS        : {fps}")
print(f"Codec      : {codec}")

# Measure actual FPS
frame_count = 0
start = time.time()
duration = 10

while time.time() - start < duration:
    ret, frame = cap.read()

    if not ret:
        print("Mat frame / loi ket noi")
        continue

    frame_count += 1

actual_fps = frame_count / (time.time() - start)

print(f"Actual FPS : {actual_fps:.2f}")

cap.release()
