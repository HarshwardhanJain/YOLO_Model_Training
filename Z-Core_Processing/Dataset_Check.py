from ultralytics import YOLO
model = YOLO("yolov8n.yaml")
model.check_data(r"Z - Main\config_test.yaml")
