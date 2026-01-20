import cv2
import numpy as np
import json
import os

class UprightTPoseEstimator:
    def __init__(self, camera_matrix, dist_coeffs):
        self.camera_matrix = np.array(camera_matrix, dtype=np.float32)
        self.dist_coeffs = np.array(dist_coeffs, dtype=np.float32)
        
        # 3D Model Points (in cm)
        # Order: [Top-Middle, Top-Left, Top-Right, Bottom]
        self.model_points = np.array([
            (0.0,   0.0, 0.0),  # Top-Middle (TM) - Origin
            (-5.0, 0.0, 0.0),  # Top-Left (TL)
            (5.0,  0.0, 0.0),  # Top-Right (TR)
            (0.0, -10.0, 0.0)   # Bottom (B)
        ], dtype=np.float32)

        # Axis lengths for visualization (5cm)
        self.axis_points = np.array([
            (5.0, 0, 0), (0, 5.0, 0), (0, 0, 5.0)
        ], dtype=np.float32)

    def get_refined_blobs(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Threshold: Adjust 245 based on your IR marker brightness
        _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        centers = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 2:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = M["m10"] / M["m00"]
                    cY = M["m01"] / M["m00"]
                    centers.append([cX, cY])
        
        if len(centers) == 4:
            centers = np.array(centers, dtype=np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            return cv2.cornerSubPix(gray, centers, (5, 5), (-1, -1), criteria)
        return None

    def sort_t_points(self, points):
        pts = np.array(points)
        # Bottom is the largest Y (downward in image)
        bottom_idx = np.argmax(pts[:, 1])
        bottom = pts[bottom_idx]
        
        top_row = np.delete(pts, bottom_idx, axis=0)
        # Sort top row by X: [Left, Middle, Right]
        top_row = top_row[top_row[:, 0].argsort()]
        
        return np.array([top_row[1], top_row[0], top_row[2], bottom], dtype=np.float32)

    def process_frame(self, frame):
        centers = self.get_refined_blobs(frame)
        if centers is not None:
            sorted_pts = self.sort_t_points(centers)
            
            success, rvec, tvec = cv2.solvePnP(
                self.model_points, sorted_pts, 
                self.camera_matrix, self.dist_coeffs, 
                flags=cv2.SOLVEPNP_IPPE
            )

            if success:
                # Print results to console
                t = tvec.flatten()
                print(f"Distance: {np.linalg.norm(t):.2f}cm | X:{t[0]:.1f} Y:{t[1]:.1f} Z:{t[2]:.1f}")
                
                # Visuals
                img_pts, _ = cv2.projectPoints(self.axis_points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
                origin = tuple(sorted_pts[0].ravel().astype(int))
                img_pts = img_pts.astype(int)
                
                cv2.line(frame, origin, tuple(img_pts[0].ravel()), (0, 0, 255), 2) # X-Red
                cv2.line(frame, origin, tuple(img_pts[1].ravel()), (0, 255, 0), 2) # Y-Green
                cv2.line(frame, origin, tuple(img_pts[2].ravel()), (255, 0, 0), 2) # Z-Blue
                
                for i, pt in enumerate(sorted_pts):
                    cv2.circle(frame, tuple(pt.astype(int)), 5, (255, 255, 0), -1)
        
        return frame

def load_calibration(path="camera_params.json"):
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
            print("Intrinsics Loaded from JSON")
            return np.array(data["camera_matrix"]), np.array(data["dist_coeff"])
    else:
        print("Warning: Calibration file not found. Using generic 720p guesses.")
        K = np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]])
        D = np.zeros((5, 1))
        return K, D

if __name__ == "__main__":
    K, D = load_calibration()
    estimator = UprightTPoseEstimator(K, D)
    
    cap = cv2.VideoCapture(2) # 0 is usually the built-in webcam or first USB camera
    
    if not cap.isOpened():
        print("Error: Could not open video source.")
        exit()

    print("Starting Pose Estimation. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output_frame = estimator.process_frame(frame)
        
        cv2.imshow("Drone Vision - Backpack Tracking", output_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()