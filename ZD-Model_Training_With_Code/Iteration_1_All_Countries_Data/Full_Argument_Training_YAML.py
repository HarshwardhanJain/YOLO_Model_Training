# ZD-Model_Training_With_Code\Full_Argument_Training_YAML.py

from ultralytics import YOLO
import os
import datetime
import json

def main():
    # 1. OUTPUT FOLDER: model name + date + time
    model_path = r"E:\YOLO-Quick-Setup\YOLOyaml\yolov8x.yaml"
    now = datetime.datetime.now().strftime("%m%d%Y_%H%M%S")
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    out_dir = os.path.join(
        r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO_Output_3",
        f"{model_name}_{now}"
    )
    os.makedirs(out_dir, exist_ok=True)

    # 2. LOAD MODEL
    model = YOLO(model_path)

    # 3. COMMON ARGUMENTS FOR BOTH TRAIN & VAL
    common_args = dict(
        data       = r"ZD-Model_Training_With_Code\data.yaml",   # path to dataset config (points to your filtered dataset)
        imgsz      = 1024,                                       # higher res for cracks
        batch      = -1,                                         # -1 - auto-fit the largest batch that fits VRAM
        device     = 'cuda:0',                                   # GPU
        workers    = 8,                                          # dataloader workers
        project    = out_dir,                                    # custom output root
        name       = None,                                       # run name (let Ultralytics pick)
        single_cls = False,                                      # multi-class
        classes    = None,                                       # use all classes in data.yaml
        plots      = True                                        # save plots (loss curves, PR, etc.)
    )

    # 4. TRAIN-SPECIFIC ARGUMENTS
    train_args = dict(
        # Core settings
        epochs        = 100,
        time          = None,
        patience      = 40,
        save          = True,
        save_period   = 10,
        cache         = 'ram',
        pretrained    = False,
        optimizer     = 'auto',
        seed          = 0,
        deterministic = False,
        rect          = False,   # keep False for train; True is used for val below
        multi_scale   = True,    # slight robustness without mosaic
        cos_lr        = True,
        close_mosaic  = 0,
        resume        = False,
        amp           = True,
        fraction      = 1.0,
        freeze        = None,

        # Optimizer & LR settings
        lr0            = 0.01,
        lrf            = 0.01,
        momentum       = 0.937,
        weight_decay   = 0.0005,
        warmup_epochs  = 3.0,
        warmup_momentum= 0.8,
        warmup_bias_lr = 0.1,

        # Loss gains (detection-relevant only)
        box   = 5.0,
        cls   = 0.7,
        dfl   = 1.5,

        # Validation during training
        val   = True,

        # In-training augmentation (your exact choices)
        augment        = True,
        mosaic         = 0.0,
        mixup          = 0.0,
        cutmix         = 0.0,
        copy_paste     = 0.0,
        auto_augment   = None,
        erasing        = 0.0,

        # Color-space augmentations
        hsv_h = 0.0,
        hsv_s = 0.4,      # per your request
        hsv_v = 0.0,

        # Geometric augmentations
        flipud      = 0.0,
        fliplr      = 1.0,      # CAUTION: set to 1.0 as requested
        degrees     = 0.0,
        translate   = 0.0,
        scale       = 0.0,
        shear       = 5.0,
        perspective = 0.0005
    )

    # 5. VAL-SPECIFIC ARGUMENTS
    val_args = dict(
        # Detection thresholds & output
        conf      = 0.4,
        iou       = 0.5,
        max_det   = 300,
        save_json = True,

        # Performance options
        half      = True,
        dnn       = False,

        # Inference modes
        rect         = True,     # rectangular evaluation batches
        split        = 'val',
        augment      = False,
        agnostic_nms = False,
        visualize    = False,

        # Optional filtering
        save_txt  = False,
        save_conf = False,

        # Logging & metadata
        verbose = True,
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
