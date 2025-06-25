import cv2
import os
import time

cap = cv2.VideoCapture('http://10.0.1.3:8080/video')

output_dir = "test_raw"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "raw_output.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None or fps != fps or fps < 1:
    fps = 30

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if width == 0 or height == 0:
    width, height = 640, 480

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

cv2.namedWindow('Raw MJPEG Stream', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Raw MJPEG Stream', 960, 540)

frames = 0
start = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    frames += 1
    out.write(frame)
    cv2.imshow('Raw MJPEG Stream', frame)

    if frames % 50 == 0:
        elapsed = time.time() - start
        print(f"Average FPS: {frames / elapsed:.2f}")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exit command received.")
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Video saved to {output_path}")
