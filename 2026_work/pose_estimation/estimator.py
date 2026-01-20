import cv2
import numpy as np

class UprightTPoseEstimator:
    def __init__(self, camera_matrix, dist_coeffs):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        
        # 3D Model Points (in cm)
        # Order: [Top-Middle, Top-Left, Top-Right, Bottom]
        self.model_points = np.array([
            (0.0,   0.0, 0.0),  # Top-Middle (TM)
            (-10.0, 0.0, 0.0),  # Top-Left (TL)
            (10.0,  0.0, 0.0),  # Top-Right (TR)
            (0.0, -15.0, 0.0)   # Bottom (B)
        ], dtype=np.float32)

        self.axis_points = np.array([
            (5.0, 0, 0), (0, 5.0, 0), (0, 0, 5.0)
        ], dtype=np.float32)

    def get_refined_blobs(self, frame):
        """Extracts and refines centroids of the 4 brightest points."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Masking
        _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY)
        
        # 2. Blob Detection
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        centers = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 2:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = M["m10"] / M["m00"]
                    cY = M["m01"] / M["m00"]
                    centers.append([cX, cY])
        
        # 3. Sub-pixel refinement for better drone stability
        if len(centers) == 4:
            centers = np.array(centers, dtype=np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            centers = cv2.cornerSubPix(gray, centers, (5, 5), (-1, -1), criteria)
            return centers
        
        return None

    def sort_t_points(self, points):
        """
        Sorts points into [Top-Middle, Top-Left, Top-Right, Bottom].
        Logic: The 'Bottom' is the outlier furthest from the top row line.
        """
        pts = np.array(points)
        
        # 1. Identify the Bottom point (the one with the largest Y in image space)
        # Note: In OpenCV images, Y increases downwards.
        bottom_idx = np.argmax(pts[:, 1])
        bottom = pts[bottom_idx]
        
        top_row = np.delete(pts, bottom_idx, axis=0)
        
        # 2. Sort the top row by X-coordinate
        # This gives us [Left, Middle, Right]
        top_row = top_row[top_row[:, 0].argsort()]
        
        top_left = top_row[0]
        top_middle = top_row[1]
        top_right = top_row[2]
        
        return np.array([top_middle, top_left, top_right, bottom], dtype=np.float32)

    def process_frame(self, frame):
        centers = self.get_refined_blobs(frame)
        
        if centers is not None:
            sorted_pts = self.sort_t_points(centers)
            
            # 4. PnP Pipeline
            success, rvec, tvec = cv2.solvePnP(
                self.model_points, 
                sorted_pts, 
                self.camera_matrix, 
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE
            )

            if success:
                # Output Results
                rmat, _ = cv2.Rodrigues(rvec) # Convert vector to 3x3 matrix
                print(f"Pos: {tvec.flatten()} | Rot: {rvec.flatten()}")
                
                # Visual Overlay
                img_pts, _ = cv2.projectPoints(
                    self.axis_points, rvec, tvec, self.camera_matrix, self.dist_coeffs
                )
                origin = tuple(sorted_pts[0].ravel().astype(int)) # Draw at Top-Middle
                
                img_pts = img_pts.astype(int)
                cv2.line(frame, origin, tuple(img_pts[0].ravel()), (0, 0, 255), 2) # X
                cv2.line(frame, origin, tuple(img_pts[1].ravel()), (0, 255, 0), 2) # Y
                cv2.line(frame, origin, tuple(img_pts[2].ravel()), (255, 0, 0), 2) # Z
                
                # Label markers for debugging
                for i, pt in enumerate(sorted_pts):
                    cv2.putText(frame, str(i), tuple(pt.astype(int)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

        return frame

# Initialization using typical RealSense D435 params (Full HD)
# camera_matrix = np.array([[1380, 0, 960], [0, 1380, 540], [0, 0, 1]], dtype=np.float32)
# dist_coeffs = np.zeros((4, 1)) # RealSense is often pre-rectified

# estimator = UprightTPoseEstimator(camera_matrix, dist_coeffs)

import json

with open("camera_params.json", "r") as f:
    data = json.load(f)
    K = np.array(data["camera_matrix"])
    D = np.array(data["dist_coeff"])

# Initialize your estimator with these real values
estimator = UprightTPoseEstimator(K, D)

# ... (Standard cv2.VideoCapture loop as in previous block)