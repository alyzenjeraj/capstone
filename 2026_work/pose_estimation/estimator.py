import time
import json
import cv2
import numpy as np
from picamera2 import Picamera2


class UprightTPoseEstimator:
    def __init__(self, camera_matrix, dist_coeffs):
        self.camera_matrix = np.array(camera_matrix, dtype=np.float32)
        self.dist_coeffs = np.array(dist_coeffs, dtype=np.float32)

        # 3D Model Points (cm)
        self.model_points = np.array([
            (0.0,   0.0, 0.0),   # Top-Middle (TM) - Origin
            (-5.0,  0.0, 0.0),   # Top-Left (TL)
            (5.0,   0.0, 0.0),   # Top-Right (TR)
            (0.0, 10.0, 0.0)     # Bottom (B)
        ], dtype=np.float32)

    def process_frame(self, frame_bgr, thresh_val):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # Binary mask
        _, mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

        # Find blobs via contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        centers = []
        debug_blob_frame = frame_bgr.copy()

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = M["m10"] / M["m00"]
                    cY = M["m01"] / M["m00"]
                    centers.append([cX, cY])
                    cv2.circle(debug_blob_frame, (int(cX), int(cY)), 5, (0, 255, 255), 1)

        # If not exactly 4 points, return debug views anyway
        if len(centers) != 4:
            cv2.putText(
                debug_blob_frame,
                f"Blobs: {len(centers)} (need 4)",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
            return None, mask, debug_blob_frame

        centers = np.array(centers, dtype=np.float32)

        # cornerSubPix expects shape (N,1,2)
        corners_in = centers.reshape(-1, 1, 2)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, corners_in, (5, 5), (-1, -1), criteria)
        refined_pts = refined.reshape(-1, 2)

        sorted_pts = self.sort_t_points(refined_pts)

        # Debug point ordering
        labels = ["1: TM (origin)", "2: TL", "3: TR", "4: B"]
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

        for i, pt in enumerate(sorted_pts):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(debug_blob_frame, (x, y), 6, colors[i], -1)
            cv2.putText(
                debug_blob_frame, labels[i], (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[i], 2
            )

        success, rvec, tvec = cv2.solvePnP(
            self.model_points,
            sorted_pts,
            self.camera_matrix,
            self.dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )

        out = frame_bgr.copy()
        if success:
            axis_length = 5.0
            cv2.drawFrameAxes(out, self.camera_matrix, self.dist_coeffs, rvec, tvec, axis_length, 3)

            for i, pt in enumerate(sorted_pts):
                cv2.putText(
                    out, str(i), tuple(pt.astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                )
        else:
            cv2.putText(out, "solvePnP failed", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        return out, mask, debug_blob_frame

    def sort_t_points(self, points_4x2):
        """
        Your original logic:
        - bottom = max y
        - remaining 3 are "top row", sorted by x
        - return [middle_x, left_x, right_x, bottom]
        """
        pts = np.array(points_4x2, dtype=np.float32)
        bottom_idx = int(np.argmax(pts[:, 1]))
        bottom = pts[bottom_idx]

        top_row = np.delete(pts, bottom_idx, axis=0)
        top_row = top_row[top_row[:, 0].argsort()]  # left, middle, right by x

        # TM is the middle of the three by x
        return np.array([top_row[1], top_row[0], top_row[2], bottom], dtype=np.float32)


def nothing(x):
    pass


class PiCameraFrameSource:
    def __init__(self, size=(640, 480), fps=30):
        self.picam2 = Picamera2()
        config = self.picam2.create_video_configuration(
            main={"size": size, "format": "RGB888"},
            controls={"FrameRate": fps},
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(0.5)

    def read(self):
        rgb = self.picam2.capture_array()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return True, bgr

    def release(self):
        self.picam2.stop()


if __name__ == "__main__":
    with open("camera_params.json", "r") as f:
        data = json.load(f)
        K, D = np.array(data["camera_matrix"]), np.array(data["dist_coeff"])

    estimator = UprightTPoseEstimator(K, D)

    cam = PiCameraFrameSource(size=(640, 480), fps=30)

    cv2.namedWindow("Tuning")
    cv2.createTrackbar("Threshold", "Tuning", 200, 255, nothing)

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                break

            t_val = cv2.getTrackbarPos("Threshold", "Tuning")
            main_out, mask_out, blob_out = estimator.process_frame(frame, t_val)

            # Always show debug views (mask/blob) so you can tune threshold even if pose fails
            if mask_out is not None:
                cv2.imshow("1. Binary Mask (Adjust Threshold)", mask_out)
            if blob_out is not None:
                cv2.imshow("2. Detected Blobs", blob_out)
            if main_out is not None:
                cv2.imshow("3. Final Pose", main_out)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
