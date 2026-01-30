import cv2
import os

# Helps reduce buffering on Windows FFMPEG builds
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|max_delay;0"

RTSP_URL = "rtsp://192.168.137.108:8554/baseaxipcie1000120000rp1i2c88000imx7081a"

cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

if not cap.isOpened():
    raise RuntimeError("Failed to open RTSP stream")

cv2.namedWindow("RTSP Stream", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame grab failed")
        break

    cv2.imshow("RTSP Stream", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
