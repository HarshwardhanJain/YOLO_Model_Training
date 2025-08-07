import os
import datetime
import json
from ultralytics import YOLO

def main():
    # --- CONFIGURATION ---
    model_weights = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO-Output-2\output_model_1\runs\20250703_202311_110073_yolo11x\weights\best.pt"
    data_yaml = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO-Output-2\output_model_1\config.yaml"
    
    # Output folder
    now = datetime.datetime.now().strftime("%m%d%Y_%H%M%S")
    val_out_dir = os.path.join(
        r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO-Output-2\output_model_1\runs\20250703_202311_110073_yolo11x",
        f"val_{now}"
    )
    os.makedirs(val_out_dir, exist_ok=True)
    
    # Load trained model
    model = YOLO(model_weights)
    
    # Validation arguments
    val_args = dict(
        data         = data_yaml,
        imgsz        = 704,
        batch        = 40,
        device       = 'cuda:0',
        workers      = 4,
        project      = val_out_dir,
        name         = None,
        conf         = 0.25,
        iou          = 0.45,
        max_det      = 300,
        save_json    = False,
        save_txt     = False,
        save_conf    = False,
        half         = True,
        dnn          = False,
        rect         = True,
        split        = 'val',
        augment      = False,
        agnostic_nms = False,
        visualize    = False,
        verbose      = True,
        plots        = True,
    )
    
    # Save val config for reproducibility
    with open(os.path.join(val_out_dir, "val_config.json"), "w") as f:
        json.dump(val_args, f, indent=2)
    
    # --- RUN VALIDATION ---
    results_val = model.val(**val_args)
    
    print("\nValidation results:")
    print(results_val)
    print(f"\nYOLO-format predictions saved in: {os.path.join(val_out_dir, 'labels')}")
    print("You can now run the visualization script for error review and cleaning.")

if __name__ == '__main__':
    main()
