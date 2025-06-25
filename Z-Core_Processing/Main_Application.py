from ultralytics import YOLO

def train_model():
    # 1. Load your model configuration (or weights).
    #    – To change architecture depth/width or anchors, point here to a .yaml model file.
    #    – To start from pretrained weights, point here to a .pt file instead.
    # Example with config:
    model = YOLO(r"Z - Main\models\yolov8m.yaml")
    # Example with weights:
    # model = YOLO(r"Z - Main\yolov8m.pt")
    
    # Load architecture only (no pretrained weights)
    # model = YOLO(r"Z - Main/models/yolov8m.yaml")

    # 2. Train with every tunable parameter:
    results = model.train(
        # — Data & experiment setup —
        data="Z - Main/config_test.yaml",  # Data Configuration File
        epochs=300,                        # Epochs
        imgsz=640,                         # Image Size
        batch=16,                          # Batch Size
        device="cuda",                     # Device
        workers=8,                         # Number of DataLoader Workers
        name="exp",                        # Experiment Name

        # — Optimizer & LR schedule —
        lr0=0.01,          # Initial Learning Rate
        lrf=0.01,          # Final Learning Rate Factor
        momentum=0.937,    # Momentum
        weight_decay=0.0005,# Weight Decay

        # — Warmup settings —
        warmup_epochs=3.0,      # Warmup Epochs
        warmup_momentum=0.8,    # Warmup Momentum
        warmup_bias_lr=0.1,     # Warmup Bias Learning Rate

        # — Loss gains —
        box=0.05,            # Box Loss Gain
        cls=0.5,             # Class Loss Gain
        dfl=1.5,             # Distribution Focal Loss Gain
        label_smoothing=0.0, # Label Smoothing
        anchor_t=4.0,        # Anchor Threshold
        fl_gamma=0.0,        # Focal Loss Gamma

        # — Data augmentation —
        hsv_h=0.015,     # Hue Augmentation
        hsv_s=0.7,       # Saturation Augmentation
        hsv_v=0.4,       # Value (Brightness) Augmentation
        degrees=0.0,     # Rotation
        translate=0.1,   # Translation
        scale=0.5,       # Scaling
        shear=0.0,       # Shearing
        mosaic=1.0,      # Mosaic Augmentation
        mixup=0.0,       # Mixup Augmentation
        copy_paste=0.0,  # Copy-Paste Augmentation

        # — Inference/Post‐processing —
        conf=0.25,    # Confidence Threshold
        iou=0.45,     # IoU Threshold for NMS
        max_det=300,  # Maximum Detections per Image

        # — Model architecture overrides —
        depth_multiple=0.33,   # Depth Multiple
        width_multiple=0.50,   # Width Multiple
        anchors=[              # Anchors (per‐scale anchor boxes)
            [12,16, 19,36, 40,28],
            [36,75, 76,55, 72,146],
            [142,110, 192,243, 459,401],
        ],
    )

if __name__ == "__main__":
    train_model()
