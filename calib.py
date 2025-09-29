import cv2
import numpy as np
import os

# Checkerboard dimensions (change if your pattern is different)
CHECKERBOARD = (9, 6)  # (columns, rows) of inner corners
SQUARE_SIZE = 1.0  # Set to your square size in real-world units (e.g., 1.0 for 1cm)

# Termination criteria for corner sub-pixel refinement
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Prepare object points (0,0,0), (1,0,0), ... (8,5,0)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0 : CHECKERBOARD[0], 0 : CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 3d points in real world space
imgpoints = []  # 2d points in image plane.

cap = cv2.VideoCapture(0)
print(
    "Press SPACE to capture a frame for calibration. Press ESC to finish and calibrate."
)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    display = frame.copy()
    if found:
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners, found)
    cv2.imshow("Calibration", display)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == 32 and found:  # SPACE
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        objpoints.append(objp)
        print(f"Captured {len(objpoints)} frame(s)")

cap.release()
cv2.destroyAllWindows()

if len(objpoints) < 5:
    print("Not enough samples for calibration. Capture at least 5 good frames.")
    exit(1)

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)
print("Calibration successful! Camera matrix and distortion coefficients:")
print("Camera matrix:\n", mtx)
print("Distortion coefficients:\n", dist.ravel())

# Save results
np.savez("calibration_data.npz", camera_matrix=mtx, dist_coeffs=dist)
print("Calibration data saved to calibration_data.npz")
