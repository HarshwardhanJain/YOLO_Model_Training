import cv2
import torch
import os
from ultralytics import YOLO
from tqdm import tqdm


def detect_damage_video(
    input_path,
    output_path,
    model_path,
    conf=0.7,
    iou=0.5,
    frame_step=1
):
    """
    YOLO video detection with progress bar
    """

    # -------- DEVICE --------
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {'GPU' if device == 0 else 'CPU'}")

    # -------- LOAD MODEL --------
    model = YOLO(model_path)

    # -------- VIDEO INPUT --------
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Error opening input video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # -------- ENSURE OUTPUT FOLDER --------
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # -------- VIDEO WRITER --------
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not out.isOpened():
        raise ValueError("Error: VideoWriter failed to open")

    frame_count = 0

    # -------- PROGRESS BAR --------
    pbar = tqdm(total=total_frames, desc="Processing Video", unit="frame")

    # -------- PROCESS LOOP --------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # -------- FRAME SKIPPING --------
        if frame_step > 1 and frame_count % frame_step != 0:
            out.write(frame)
            pbar.update(1)
            continue

        # -------- INFERENCE --------
        results = model(
            frame,
            conf=conf,
            iou=iou,
            device=device,
            half=True,
            verbose=False
        )

        result = results[0]

        # -------- DRAW DETECTIONS --------
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score = float(box.conf[0])
            cls = int(box.cls[0])

            label = f"{model.names[cls]} {score:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)

            cv2.putText(frame, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        out.write(frame)
        pbar.update(1)

    # -------- CLEANUP --------
    pbar.close()
    cap.release()
    out.release()

    print(f"Done. Output saved at: {output_path}")

detect_damage_video(
    input_path=r"F:\App Developement HARSAC\Extras\Damages\input1.mp4",
    output_path=r"F:\YOLO_Model_Training\ZC-Video_Prediction_Module\videos\Predicted_New\run5\input1.mp4",
    model_path=r"F:\App Developement HARSAC\Road_Application_Server\detection_model_v2.pt",
    conf=0.6,
    iou=0.5,
    frame_step=3
)
