# config.py

MODEL_PATH = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model\converted_model.onnx"
IRIUN_DEVICE_INDEX = 0
CONFIDENCE_THRESHOLD = 0.2
IOU_THRESHOLD = 0.1

CLASS_NAMES = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40",
    4: "D43",
    5: "D44",
}

RESULT_CSV = r"ZC-Image_Prediction_Module\iriun_webcam\detections_log.csv"

# DEDUP_METHOD = "bbox"
# DEDUP_METHOD = "class_count"
# DEDUP_METHOD = "conf_rounded"
# DEDUP_METHOD = "iou"
DEDUP_METHOD = "none"
