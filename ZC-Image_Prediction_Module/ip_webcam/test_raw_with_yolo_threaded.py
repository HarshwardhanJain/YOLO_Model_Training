from ultralytics import YOLO
import cv2
import os
import threading
import time

model = YOLO(r'D:\Seminar Research - Sem 6th\Second PC\YOLOTrainer\runs\detect\train5\weights\best.pt')
cap = cv2.VideoCapture('http://10.0.1.3:8080/video')

output_dir = "test_yolo"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "yolo_output.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or fps is None or fps != fps or fps < 1:
    fps = 30

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if width == 0 or height == 0:
    width, height = 640, 480

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

cv2.namedWindow('YOLO MJPEG Stream', cv2.WINDOW_NORMAL)
cv2.resizeWindow('YOLO MJPEG Stream', 960, 540)

frame_lock = threading.Lock()
shared = {"raw": None, "annotated": None, "stopped": False}

def yolo_worker():
    while not shared["stopped"]:
        with frame_lock:
            frame = shared["raw"]
        if frame is not None:
            results = model(frame)
            annotated = results[0].plot()
            with frame_lock:
                shared["annotated"] = annotated

thread = threading.Thread(target=yolo_worker, daemon=True)
thread.start()

frames = 0
start = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    with frame_lock:
        shared["raw"] = frame.copy()
        annotated = shared["annotated"]

    display_frame = annotated if annotated is not None else frame

    out.write(display_frame)
    cv2.imshow('YOLO MJPEG Stream', display_frame)

    frames += 1
    if frames % 50 == 0:
        elapsed = time.time() - start
        print(f"Average FPS: {frames / elapsed:.2f}")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exit command received. Exiting...")
        break

shared["stopped"] = True
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Final video saved to {output_path} at {fps} FPS")
