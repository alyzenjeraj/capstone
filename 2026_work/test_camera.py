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

import cv2


def main(camera_index=2, out_dir="captures"):
	os.makedirs(out_dir, exist_ok=True)

	cap = cv2.VideoCapture(camera_index)
	if not cap.isOpened():
		print(f"ERROR: cannot open camera {camera_index}")
		return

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

