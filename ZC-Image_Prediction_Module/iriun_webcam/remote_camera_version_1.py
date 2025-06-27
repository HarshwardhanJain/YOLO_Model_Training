from ultralytics import YOLO
import cv2
import time
from collections import Counter
import torch

def main():
    model_path = r'D:\Seminar Research - Sem 6th\Second PC\YOLOTrainer\runs\detect\train5\weights\best.pt'
    # model_path = r'E:\YOLO-Quick-Setup\YOLOTrainer\runs\detect\train5\weights\best.pt'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    model = YOLO(model_path)
    model.fuse()
    model.to(device)
    if device == 'cuda':
        model.half()

    # Hardcoded Iriun Webcam device index - change this to your actual index
    IRIUN_DEVICE_INDEX = 1
    # IRIUN_DEVICE_INDEX = 0

    cap = cv2.VideoCapture(IRIUN_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"Cannot open webcam device {IRIUN_DEVICE_INDEX}")
        return
    print(f"Using webcam device index: {IRIUN_DEVICE_INDEX}")

    fps_history = []
    input_width, input_height = 320, 240

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame = cv2.resize(frame, (input_width, input_height))

        results = model(frame)
        inference_time = (time.time() - start_time) * 1000

        annotated_frame = results[0].plot()

        boxes = results[0].boxes
        num_detections = len(boxes) if boxes is not None else 0
        classes = [int(box.cls.cpu()) for box in boxes] if boxes is not None else []
        class_counts = Counter(classes)

        fps = 1000 / inference_time if inference_time > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        print(f"Frame: {input_width}x{input_height} | Detections: {num_detections} | "
              f"Inference: {inference_time:.1f} ms | Avg FPS: {avg_fps:.1f}")

        if num_detections > 0:
            print(" Detected classes and counts:", dict(class_counts))

        cv2.imshow("YOLO Detection - Press q to quit", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
