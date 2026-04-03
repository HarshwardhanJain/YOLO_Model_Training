# ZD-Model_Training_With_Code\Iteration_2_Indian_Roads\Full_Argument_Training_PT.py
# Fine-tuning: starts from Iteration 1 best.pt (yolo11x, nc=6, imgsz=704)

from ultralytics import YOLO
import os
import datetime
import json

def main():
    # 1. OUTPUT FOLDER
    model_path = r"F:\Seminar Research - Sem 6th\latest_train_model\best.pt"
    now = datetime.datetime.now().strftime("%m%d%Y_%H%M%S")
    out_dir = os.path.join(
        r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO_Output_5_IndianRoads_Finetune",
        f"finetune_{now}"
    )
    os.makedirs(out_dir, exist_ok=True)

    # 2. LOAD MODEL (from trained weights)
    model = YOLO(model_path)

    # 3. COMMON ARGUMENTS FOR BOTH TRAIN & VAL
    common_args = dict(
        data       = r"F:\YOLO_Model_Training\ZD-Model_Training_With_Code\Iteration_2_Indian_Roads\data.yaml",
        imgsz      = 704,          # matched from checkpoint
        batch      = 20,           # matched from checkpoint
        device     = 'cuda:0',
        workers    = 10,           # matched from checkpoint
        project    = out_dir,
        name       = None,
        single_cls = False,
        classes    = None,
        plots      = True
    )

    # 4. TRAIN-SPECIFIC ARGUMENTS
    # Fine-tuning changes vs original run:
    #   - lr0 reduced 10x  (don't overwrite existing weights aggressively)
    #   - lrf reduced 10x
    #   - epochs reduced   (fine-tuning converges faster)
    train_args = dict(
        # Core settings
        epochs        = 50,        # original ran 22/150; fine-tune needs fewer
        time          = None,
        patience      = 15,        # matched from checkpoint
        save          = True,
        save_period   = -1,        # matched from checkpoint (only saves best & last)
        cache         = False,     # 2 lakh images — ram/disk cache not feasible
        pretrained    = True,
        optimizer     = 'sgd',     # matched from checkpoint
        seed          = 0,
        deterministic = True,      # matched from checkpoint
        rect          = False,
        multi_scale   = False,
        cos_lr        = False,     # matched from checkpoint
        close_mosaic  = 10,        # matched from checkpoint
        resume        = False,
        amp           = True,
        fraction      = 1.0,
        freeze        = None,

        # Optimizer & LR — reduced 10x from original for fine-tuning
        lr0            = 0.0003,   # original: 0.003
        lrf            = 0.001,    # original: 0.01
        momentum       = 0.937,
        weight_decay   = 0.0005,
        warmup_epochs  = 3.0,
        warmup_momentum= 0.8,
        warmup_bias_lr = 0.1,

        # Loss gains — matched from checkpoint (YOLO11 scaling, NOT YOLOv8)
        box   = 0.05,              # do NOT use 5.0 — that is YOLOv8 scaling
        cls   = 0.6,
        dfl   = 1.5,

        # Validation during training
        val   = True,

        # Augmentation — matched from checkpoint
        augment        = True,
        mosaic         = 1.0,
        mixup          = 0.15,
        copy_paste     = 0.05,
        auto_augment   = 'randaugment',
        erasing        = 0.4,

        # Color-space augmentations
        hsv_h = 0.015,
        hsv_s = 0.7,
        hsv_v = 0.4,

        # Geometric augmentations
        flipud      = 0.0,
        fliplr      = 0.5,
        degrees     = 5.0,
        translate   = 0.2,
        scale       = 0.6,
        shear       = 1.0,
        perspective = 0.0
    )

    # 5. VAL-SPECIFIC ARGUMENTS
    val_args = dict(
        conf      = 0.25,          # matched from checkpoint
        iou       = 0.45,          # matched from checkpoint
        max_det   = 300,
        save_json = True,
        half      = False,         # matched from checkpoint
        dnn       = False,
        rect         = True,
        split        = 'val',
        augment      = False,
        agnostic_nms = False,
        visualize    = False,
        save_txt  = False,
        save_conf = False,
        verbose   = True,
    )

    # 6. SAVE CONFIGURATION TO OUTPUT FOLDER
    args_dict = {
        "model": model_path,
        "common_args": common_args,
        "train_args": train_args,
        "val_args": val_args,
    }
    with open(os.path.join(out_dir, "training_config.json"), "w") as f:
        json.dump(args_dict, f, indent=2)

    # 7. Merge and run training
    results_train = model.train(**common_args, **train_args)

    # 8. Merge and run validation
    results_val = model.val(**common_args, **val_args)

    # 9. PRINT RESULTS
    print("TRAIN RESULTS:")
    print(results_train)

    print("\nVAL RESULTS:")
    print(results_val)


if __name__ == '__main__':
    main()
