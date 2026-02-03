#!/usr/bin/env python3
"""
Minimal OpenCV webcam demo.

- Press 's' to save the current frame (saved in ./captures).
- Press 'q' or ESC to quit.

Run:
	python test_camera.py

Optional: install dependency with
	pip install opencv-python
"""

import os
from datetime import datetime
import time

import cv2
from picamera2 import Picamera2


class PiCameraFrameSource:
    def __init__(self, size=(2304, 1296), fps=30):
        self.picam2 = Picamera2(camera_num=0)
        config = self.picam2.create_video_configuration(
            main={"size": size, "format": "BGR888"},
            controls={"FrameRate": fps},
        )
        self.picam2.configure(config)
        self.picam2.start()
        # self.picam2.set_controls({"ExposureTime": 300})
        time.sleep(0.5)

    def read(self):
        rgb = self.picam2.capture_array()
        rgb = cv2.resize(rgb, (2304, 1296))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return True, bgr

    def release(self):
        self.picam2.stop()

def main(camera_index=0, out_dir="captures"):
	os.makedirs(out_dir, exist_ok=True)

	# cap = cv2.VideoCapture(camera_index)
	cap = PiCameraFrameSource(size=(1640, 1232), fps=30)
	# if not cap.isOpened():
	# 	print(f"ERROR: cannot open camera {camera_index}")
	# 	return

	print("Camera opened. Press 's' to save a frame, 'q' or ESC to quit.")

	saved = 0
	try:
		while True:
			ret, frame = cap.read()
			if not ret:
				print("Failed to read frame from camera")
				break

			# show frame
			cv2.imshow('camera', frame)

			key = cv2.waitKey(1) & 0xFF
			if key == ord('s'):
				fname = datetime.now().strftime("%Y%m%d_%H%M%S_%f.jpg")
				path = os.path.join(out_dir, fname)
				cv2.imwrite(path, frame)
				saved += 1
				print(f"Saved {saved}: {path}")
			elif key == ord('q') or key == 27:
				break

	finally:
		cap.release()
		cv2.destroyAllWindows()


if __name__ == '__main__':
	main()

