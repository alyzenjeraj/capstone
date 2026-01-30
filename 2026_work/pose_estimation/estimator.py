import cv2
import numpy as np
import json
import os

class UprightTPoseEstimator:
    def __init__(self, camera_matrix, dist_coeffs):
        self.camera_matrix = np.array(camera_matrix, dtype=np.float32)
        self.dist_coeffs = np.array(dist_coeffs, dtype=np.float32)

        # 3D Model Points (in cm)
        # Upside-down T: stem point is above the horizontal bar in image coords.
        self.model_points = np.array([
            (0.0,   0.0, 0.0),   # Bar-Middle (BM) - Origin
            (-5.0,  0.0, 0.0),   # Bar-Left (BL)
            (5.0,   0.0, 0.0),   # Bar-Right (BR)
            (0.0, -10.0, 0.0)    # Stem-Top (ST)
        ], dtype=np.float32)

        self.axis_points = np.array([
            (5.0, 0, 0), (0, 5.0, 0), (0, 0, 5.0)
        ], dtype=np.float32)

    def process_frame(self, frame, thresh_val):
        # 1. Pre-processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2. Thresholding (Intermediary 1)
        _, mask = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

        # 3. Blob detection
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        centers = []
        debug_blob_frame = frame.copy()
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1:  # Low threshold for distant markers
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = M["m10"] / M["m00"]
                    cY = M["m01"] / M["m00"]
                    centers.append([cX, cY])
                    cv2.circle(debug_blob_frame, (int(cX), int(cY)), 5, (0, 255, 255), 1)
        # return frame, mask, debug_blob_frame
        # Need exactly 4 blobs
        if len(centers) != 4:
            print(f"Detected {len(centers)} blobs, need 4.")
            return None, None, None

        # 4. PnP Calculation
        centers = np.array(centers, dtype=np.float32)

        # Refine
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined_pts = cv2.cornerSubPix(gray, centers, (5, 5), (-1, -1), criteria)

        # Sort
        sorted_pts = self.sort_t_points(refined_pts)

        # ---- DEBUG VISUALIZATION OF PnP POINT ORDER ----
        labels = ["1: BM (origin)", "2: BL", "3: BR", "4: ST"]
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

        for i, pt in enumerate(sorted_pts):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(debug_blob_frame, (x, y), 6, colors[i], -1)
            cv2.putText(
                debug_blob_frame,
                labels[i],
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colors[i],
                2
            )

        success, rvec, tvec = cv2.solvePnP(
            self.model_points, sorted_pts,
            self.camera_matrix, self.dist_coeffs,
            flags=cv2.SOLVEPNP_SQPNP
        )

        if success:
            axis_length = 5.0  # same units as model points (cm)
            cv2.drawFrameAxes(
                frame,
                self.camera_matrix,
                self.dist_coeffs,
                rvec,
                tvec,
                axis_length,
                3
            )

            for i, pt in enumerate(sorted_pts):
                cv2.putText(frame, str(i), tuple(pt.astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return frame, mask, debug_blob_frame

    def sort_t_points(self, points):
        pts = np.array(points)
        stem_idx = np.argmin(pts[:, 1])
        stem = pts[stem_idx]
        bar_row = np.delete(pts, stem_idx, axis=0)
        bar_row = bar_row[bar_row[:, 0].argsort()]
        return np.array([bar_row[1], bar_row[0], bar_row[2], stem], dtype=np.float32)

def nothing(x):
    pass

if __name__ == "__main__":
    # Load your specific calibration
    with open("camera_params.json", "r") as f:
        data = json.load(f)
        K, D = np.array(data["camera_matrix"]), np.array(data["dist_coeff"])

    estimator = UprightTPoseEstimator(K, D)

    # Your gst-launch command translated to an OpenCV-friendly pipeline:
    # - replace autovideosink with appsink
    # - add drop=true and sync=false to keep latency low
    # gst_pipeline = (
    #     "rtspsrc location=rtsp://127.0.0.1:8554/baseaxipcie1000120000rp1i2c88000imx7081a "
    #     "latency=0 is-live=true ! "
    #     "queue ! "
    #     "decodebin ! "
    #     "videoconvert ! "
    #     "appsink drop=true sync=false"
    # )

    # os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|max_delay;0"

    # RTSP_URL = "rtsp://192.168.137.108:8554/baseaxipcie1000120000rp1i2c88000imx7081a"

    # cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

    # cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

    cap = cv2.VideoCapture(2)
    if not cap.isOpened():
        raise RuntimeError(
            "Failed to open GStreamer pipeline in OpenCV.\n"
            "Tip: confirm OpenCV was built with GStreamer support, and test the RTSP stream with gst-launch."
        )

    # Create a tuning window
    cv2.namedWindow("Tuning")
    cv2.createTrackbar("Threshold", "Tuning", 200, 255, nothing)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_val = cv2.getTrackbarPos("Threshold", "Tuning")
        main_out, mask_out, blob_out = estimator.process_frame(frame, t_val)

        if main_out is not None:
            cv2.imshow("1. Binary Mask (Adjust Threshold)", mask_out)
            cv2.imshow("2. Detected Blobs", blob_out)
            cv2.imshow("3. Final Pose", main_out)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
