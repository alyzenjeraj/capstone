import os
import json
import time
import cv2
import numpy as np
from picamera2 import Picamera2


class CameraCalibratorPi:
    def __init__(self, board_shape=(9, 6), square_size=2.5, save_dir="captures"):
        """
        board_shape: (cols, rows) of INTERNAL corners
        square_size: physical square size in your chosen unit (e.g., cm)
        """
        self.board_shape = board_shape
        self.square_size = square_size
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        # object points (0..cols-1, 0..rows-1, 0) scaled by square_size
        self.objp = np.zeros((board_shape[0] * board_shape[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:board_shape[0], 0:board_shape[1]].T.reshape(-1, 2)
        self.objp *= square_size

        self.obj_points = []
        self.img_points = []

        self.picam2 = None
        self.last_gray_shape = None

    def start_camera(self, size=(640, 480), fps=30):
        self.picam2 = Picamera2()
        config = self.picam2.create_video_configuration(
            main={"size": size, "format": "RGB888"},
            controls={"FrameRate": fps},
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(0.5)  # let AE/AWB settle

    def stop_camera(self):
        if self.picam2 is not None:
            self.picam2.stop()
            self.picam2 = None

    def grab_frame_bgr(self):
        """
        Picamera2 returns RGB; OpenCV expects BGR.
        """
        rgb = self.picam2.capture_array()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr

    def run(self):
        print("Live calibration:")
        print("  c = capture (when corners look good)")
        print("  k = calibrate + save camera_params.json")
        print("  q = quit")

        self.start_camera()

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        capture_idx = 0

        try:
            while True:
                frame = self.grab_frame_bgr()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                self.last_gray_shape = gray.shape

                # more robust flags for chessboards on varied lighting
                flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
                ret, corners = cv2.findChessboardCorners(gray, self.board_shape, flags)

                view = frame.copy()
                if ret:
                    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                    cv2.drawChessboardCorners(view, self.board_shape, corners2, ret)
                    cv2.putText(
                        view, "Corners found (press 'c' to capture)", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                    )
                else:
                    cv2.putText(
                        view, "No corners", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
                    )

                cv2.putText(
                    view, f"Captured: {len(self.obj_points)}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )

                cv2.imshow("Calibration (PiCamera2)", view)
                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):
                    break

                if key == ord('c'):
                    if not ret:
                        print("Skipping capture: corners not detected.")
                        continue

                    # Save points
                    self.obj_points.append(self.objp.copy())
                    self.img_points.append(corners2)

                    # Save image for your records
                    fname = os.path.join(self.save_dir, f"calib_{capture_idx:03d}.jpg")
                    cv2.imwrite(fname, frame)
                    print(f"Captured {fname}")
                    capture_idx += 1

                if key == ord('k'):
                    if len(self.obj_points) < 5:
                        print("Need more captures (recommend 10-20).")
                        continue
                    self.calibrate_and_save()
        finally:
            self.stop_camera()
            cv2.destroyAllWindows()

    def calibrate_and_save(self, out_file="camera_params.json"):
        if self.last_gray_shape is None:
            print("No frames processed yet.")
            return

        img_size = (self.last_gray_shape[1], self.last_gray_shape[0])  # (w,h)
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.obj_points, self.img_points, img_size, None, None
        )

        # NOTE: OpenCV returns RMS reprojection error as "ret" (float), not a boolean
        data = {
            "camera_matrix": mtx.tolist(),
            "dist_coeff": dist.tolist(),
            "rms_reproj_error": float(ret),
        }
        with open(out_file, "w") as f:
            json.dump(data, f, indent=2)

        print("\nCalibration saved:")
        print(f"  File: {out_file}")
        print(f"  RMS reprojection error: {ret}")
        print(f"  Camera Matrix:\n{mtx}")
        print(f"  Dist Coeffs:\n{dist}")


if __name__ == "__main__":
    calib = CameraCalibratorPi(board_shape=(9, 6), square_size=2.5, save_dir="captures")
    calib.run()
