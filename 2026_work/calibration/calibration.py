import numpy as np
import cv2
import glob
import json



class CameraCalibrator:
    def __init__(self, board_shape=(9, 6), square_size=2.5):
        """
        :param board_shape: Number of INTERNAL corners (cols, rows)
        :param square_size: Length of one square side in your chosen unit (e.g., cm)
        """
        self.board_shape = board_shape
        self.square_size = square_size
        
        # Prepare object points (0,0,0), (1,0,0), (2,0,0) ... (8,5,0)
        self.objp = np.zeros((board_shape[0] * board_shape[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:board_shape[0], 0:board_shape[1]].T.reshape(-1, 2)
        self.objp *= square_size

        self.obj_points = [] # 3d point in real world space
        self.img_points = [] # 2d points in image plane

    def calibrate(self, image_folder):
        images = glob.glob(f'{image_folder}/*.jpg') # Change extension if needed
        
        if not images:
            print("No images found in the specified folder.")
            return

        gray = None
        for fname in images:
            img = cv2.imread(fname)
            if img is None:
                print(f"Warning: couldn't read image '{fname}' — skipping")
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Find the chess board corners
            ret, corners = cv2.findChessboardCorners(gray, self.board_shape, None)

            if ret:
                self.obj_points.append(self.objp)
                
                # Refine corners to sub-pixel accuracy
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                self.img_points.append(corners2)

                # Draw and display the corners for verification
                cv2.drawChessboardCorners(img, self.board_shape, corners2, ret)
                cv2.imshow('Calibration Check', img)
                cv2.waitKey(100)

        cv2.destroyAllWindows()

        # Run calibration
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            self.obj_points, self.img_points, gray.shape[::-1], None, None
        )

        if ret:
            self.save_params(mtx, dist)
            print("\nCalibration Successful!")
            print(f"RMS Error: {ret}")
            print(f"Camera Matrix:\n{mtx}")
            print(f"Distortion Coeffs:\n{dist}")
        else:
            print("Calibration failed.")

    def save_params(self, mtx, dist, filename="camera_params.json"):
        data = {
            "camera_matrix": mtx.tolist(),
            "dist_coeff": dist.tolist()
        }
        with open(filename, "w") as f:
            json.dump(data, f)
        print(f"Parameters saved to {filename}")

# Usage
if __name__ == "__main__":
    # Adjust (9, 6) to your specific board's internal corners
    calib = CameraCalibrator(board_shape=(9, 6), square_size=2.5)
    calib.calibrate("captures")