import cv2

# Scan for available cameras (0-9)
available_cams = []
for i in range(10):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        available_cams.append(i)
        cap.release()

if not available_cams:
    print("No cameras found.")
    exit(1)

print("Available cameras:")
for idx in available_cams:
    print(f"Camera {idx}")

selected = None
while selected not in available_cams:
    try:
        selected = int(input(f"Select camera index {available_cams}: "))
    except ValueError:
        continue

cap = cv2.VideoCapture(selected)
print(f"Showing feed from camera {selected}. Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break
    cv2.imshow(f"Camera {selected}", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
