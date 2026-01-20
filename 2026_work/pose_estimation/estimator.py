import cv2
import numpy as np
import json
import os

class UprightTPoseEstimator:
    def __init__(self, camera_matrix, dist_coeffs):
        self.camera_matrix = np.array(camera_matrix, dtype=np.float32)
        self.dist_coeffs = np.array(dist_coeffs, dtype=np.float32)
        
        # 3D Model Points (in cm)
        self.model_points = np.array([
            (0.0,   0.0, 0.0),  # Top-Middle (TM) - Origin
            (-5.0,  0.0, 0.0),  # Top-Left (TL)
            (5.0,   0.0, 0.0),  # Top-Right (TR)
            (0.0, -10.0, 0.0)   # Bottom (B)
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
        # Draw all found contours on a debug frame (Intermediary 2)
        debug_blob_frame = frame.copy()
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1: # Low threshold for distant markers
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cX = M["m10"] / M["m00"]
                    cY = M["m01"] / M["m00"]
                    centers.append([cX, cY])
                    cv2.circle(debug_blob_frame, (int(cX), int(cY)), 5, (0, 255, 255), 1)

        # Print blob count to console for debugging
        if len(centers) != 4:
            cv2.putText(frame, f"Blobs detected: {len(centers)} (Need 4)", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # 4. PnP Calculation
        if len(centers) == 4:
            centers = np.array(centers, dtype=np.float32)
            # Refine
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            refined_pts = cv2.cornerSubPix(gray, centers, (5, 5), (-1, -1), criteria)
            
            # Sort
            sorted_pts = self.sort_t_points(refined_pts)
            
            success, rvec, tvec = cv2.solvePnP(
                self.model_points, sorted_pts, 
                self.camera_matrix, self.dist_coeffs, 
                flags=cv2.SOLVEPNP_IPPE
            )

            if success:
                # Visuals for the main frame
                img_pts, _ = cv2.projectPoints(self.axis_points, rvec, tvec, self.camera_matrix, self.dist_coeffs)
                origin = tuple(sorted_pts[0].ravel().astype(int))
                img_pts = img_pts.astype(int)
                
                cv2.line(frame, origin, tuple(img_pts[0].ravel()), (0, 0, 255), 3) # X
                cv2.line(frame, origin, tuple(img_pts[1].ravel()), (0, 255, 0), 3) # Y
                cv2.line(frame, origin, tuple(img_pts[2].ravel()), (255, 0, 0), 3) # Z
                
                for i, pt in enumerate(sorted_pts):
                    cv2.putText(frame, str(i), tuple(pt.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return frame, mask, debug_blob_frame

    def sort_t_points(self, points):
        pts = np.array(points)
        bottom_idx = np.argmax(pts[:, 1])
        bottom = pts[bottom_idx]
        top_row = np.delete(pts, bottom_idx, axis=0)
        top_row = top_row[top_row[:, 0].argsort()]
        return np.array([top_row[1], top_row[0], top_row[2], bottom], dtype=np.float32)

def nothing(x): pass

if __name__ == "__main__":
    # Load your specific calibration
    with open("camera_params.json", "r") as f:
        data = json.load(f)
        K, D = np.array(data["camera_matrix"]), np.array(data["dist_coeff"])
    
    estimator = UprightTPoseEstimator(K, D)
    cap = cv2.VideoCapture(2)
    
    # Create a tuning window
    cv2.namedWindow("Tuning")
    cv2.createTrackbar("Threshold", "Tuning", 200, 255, nothing)

    while True:
        ret, frame = cap.read()
        if not ret: break

        t_val = cv2.getTrackbarPos("Threshold", "Tuning")
        
        main_out, mask_out, blob_out = estimator.process_frame(frame, t_val)
        
        # Show all 3 views
        cv2.imshow("1. Binary Mask (Adjust Threshold)", mask_out)
        cv2.imshow("2. Detected Blobs", blob_out)
        cv2.imshow("3. Final Pose", main_out)
        
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()