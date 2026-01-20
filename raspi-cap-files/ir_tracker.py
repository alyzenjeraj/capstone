import cv2
import numpy as np

cap = cv2.VideoCapture(2)
if not cap.isOpened():
    print("Could not open camera index 2.")
    exit(1)

print("Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Threshold to find bright spots (white dots)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    # Blur to reduce noise
    blurred = cv2.GaussianBlur(thresh, (9, 9), 2)
    # Detect circles
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=50,
        param2=15,
        minRadius=3,
        maxRadius=30,
    )

    output = frame.copy()
    if circles is not None:
        circles = np.uint16(np.around(circles[0]))
        for i, (x, y, r) in enumerate(circles):
            cv2.circle(output, (x, y), r, (0, 255, 0), 2)
            cv2.putText(
                output,
                f"{i+1}",
                (x - 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

    cv2.imshow("IR Dot Tracker", output)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
