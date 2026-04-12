import cv2
import torch
import os
from ultralytics import YOLO


def detect_damage_image(
    input_path,
    output_path,
    model_path,
    conf=0.7,
    iou=0.5
):
    """
    YOLO image detection
    """

    # -------- DEVICE --------
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {'GPU' if device == 0 else 'CPU'}")

    # -------- LOAD MODEL --------
    model = YOLO(model_path)

    # -------- READ IMAGE --------
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError("Error loading image")

    # -------- INFERENCE --------
    results = model(
        image,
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

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(image, (x1, y1 - h - 10), (x1 + w, y1), (0, 255, 0), -1)

        cv2.putText(image, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    # -------- ENSURE OUTPUT FOLDER --------
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # -------- SAVE OUTPUT --------
    cv2.imwrite(output_path, image)

    print(f"Done. Output saved at: {output_path}")


# -------- RUN --------
detect_damage_image(
    input_path=r"F:\App Developement HARSAC\Extras\Damages\5.jpeg",
    output_path=r"F:\App Developement HARSAC\Extras\Damages\5_predicted.jpeg",
    model_path=r"F:\App Developement HARSAC\Road_Application_Server\detection_model_v2.pt",
    conf=0.6,
    iou=0.5
)
