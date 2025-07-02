# trainer/training_worker.py

def inmemory_training_worker(config_path):
    import os, sys, json, logging, torch
    from ultralytics import YOLO
    from datasets.in_memory_dataset import InMemoryDataset
    from torch.utils.data import DataLoader

    # Setup logging, device, etc. (reuse your code as needed)
    with open(config_path, "r") as f:
        config = json.load(f)
    yaml_path = config["yaml_path"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = YOLO(config["model_path"])
    model.to(device)

    # Load both train and val sets fully into RAM
    train_dataset = InMemoryDataset(yaml_path, split="train", augment=True, verbose=True)
    val_dataset = InMemoryDataset(yaml_path, split="val", augment=False, verbose=True)
    train_loader = DataLoader(train_dataset, batch_size=config["batch"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=config["batch"], shuffle=False, num_workers=0)

    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr0"], momentum=config["momentum"])

    for epoch in range(config["epochs"]):
        model.train()
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            results = model(imgs)
            loss = results["loss"] if isinstance(results, dict) else results[0]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Optionally validate here
        print(f"Epoch {epoch+1}/{config['epochs']} complete.")

    print("In-memory training complete.")

def training_worker():
    print("[!] training_worker() started", flush=True)
    try:
        import os, sys, json, logging, torch, traceback
        from datetime import datetime
        from torch.utils.data import DataLoader

        print(f"[Worker] Arguments received: {sys.argv}", flush=True)

        # Step 1: Parse arguments
        try:
            if "--train" not in sys.argv:
                raise RuntimeError("Missing '--train' argument! Usage: main.exe --train CONFIG_PATH.json")
            config_index = sys.argv.index("--train") + 1
            config_path = sys.argv[config_index]

            if not os.path.isfile(config_path):
                raise FileNotFoundError(f"Config file not found: {config_path}")

        except Exception as e:
            with open("crash_log.txt", "w") as f:
                f.write("[EARLY CRASH] Training process failed to start:\n")
                f.write(traceback.format_exc())
            print("Early fatal error occurred. See crash_log.txt", flush=True)
            sys.exit(1)

        if not os.path.isfile(config_path):
            print(f"Error: Config file not found: {config_path}", flush=True)
            sys.exit(1)

        print(f"[Worker] Loading training config: {config_path}", flush=True)

        # Step 2: Load configuration JSON
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
                class_info = config.get("classes", [])
                class_weights = [entry.get("weight", 1.0) for entry in class_info]
                class_oversample = [entry.get("oversample", 1.0) for entry in class_info]
                num_classes = len(class_info)
        except Exception as e:
            print(f"Failed to load JSON config: {e}", flush=True)
            sys.exit(1)

        run_id = config.get("run_id", datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        output_dir = os.path.dirname(config_path)

        # Step 3: Setup logging
        os.makedirs(output_dir, exist_ok=True)
        worker_log_path = config.get("log_path", os.path.join(output_dir, f"worker_{run_id}.log"))

        from utils.logging_utils import setup_worker_logging
        setup_worker_logging(worker_log_path)

        logging.info("Worker started with config: %s", config_path)

        # Step 4: Setup device (GPU / CPU)
        device_str = config.get("device", "cpu")
        if device_str.startswith("cuda") and torch.cuda.is_available():
            if device_str == "cuda":
                gpu_idx = 0
            elif ":" in device_str:
                try:
                    gpu_idx = int(device_str.split(":", 1)[1])
                except Exception:
                    gpu_idx = 0
            else:
                gpu_idx = 0
            try:
                torch.cuda.set_device(gpu_idx)
                free, total = torch.cuda.mem_get_info(gpu_idx)
                logging.info("Using GPU %d (free %dMB)", gpu_idx, free // 1024**2)
            except Exception as e:
                logging.warning("Failed to set CUDA device '%s', fallback to CPU. Error: %s", device_str, e)
                device_str = "cpu"
        else:
            logging.info("Using CPU")

        # Step 5: Initialize YOLO model
        try:
            from ultralytics import YOLO
            model = YOLO(config["model_path"])
        except Exception as e:
            logging.error("Failed to load YOLO model: %s", e)
            sys.exit(1)

        project = os.path.join(os.path.dirname(config["yaml_path"]), "runs")
        name = run_id

        # Step 6: Split settings into Training vs DataLoader
        dataloader_args = {
            "batch_size": config.get("batch", 1),
            "num_workers": config.get("workers", 1),
            "pin_memory": config.get("pin_memory", False),
            "persistent_workers": config.get("persistent_workers", False),
        }

        if config.get("in_memory", False):
            dataloader_args["num_workers"] = 0
        else:
            dataloader_args["num_workers"] = config.get("workers", 1)
            dataloader_args["prefetch_factor"] = config.get("prefetch_factor", 2)

        if dataloader_args.get("num_workers", 1) == 0:
            dataloader_args.pop("prefetch_factor", None)
            dataloader_args["persistent_workers"] = False

        valid_yolo_keys = {
            "epochs", "imgsz", "batch", "device", "name", "workers",
            "lr0", "lrf", "momentum", "weight_decay",
            "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
            "box", "cls", "dfl", "label_smoothing",
            "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
            "mosaic", "mixup", "copy_paste", "conf", "iou", "max_det",
            "depth_multiple", "width_multiple", "anchors"
        }
        invalid_runtime_keys = {"depth_multiple", "width_multiple", "anchors"}
        yolo_params = {
            k: config[k]
            for k in valid_yolo_keys if k in config and k not in invalid_runtime_keys
        }
        yolo_params["device"] = device_str

        if "patience" in config:
            yolo_params["patience"] = config["patience"]

        logging.debug("YOLO training parameters: %s", yolo_params)
        logging.debug("Dataloader parameters: %s", dataloader_args)

        import os
        print("==> YAML path from config:", config["yaml_path"])
        print("==> Absolute path:", os.path.abspath(config["yaml_path"]))
        print("==> Exists?", os.path.isfile(config["yaml_path"]))
        with open(config["yaml_path"], "r") as f:
            print("==> YAML file content:")
            print(f.read())

        # Step 7: Training
        try:
            print(f"[DEBUG] model.train() will use data file: {config['yaml_path']}")
            print(f"[DEBUG] File exists? {os.path.isfile(config['yaml_path'])}")
            model.train(
                data=os.path.abspath(config["yaml_path"]),
                project=project,
                exist_ok=True,
                optimizer="sgd",
                name=name,
                **{k: v for k, v in yolo_params.items() if k != "name"}
            )
        except Exception:
            logging.error("Training failed:\n%s", traceback.format_exc())
            sys.exit(1)

        logging.info("Training completed successfully.")

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            logging.info("GPU memory after training: free %dMB / total %dMB", free // 1024**2, total // 1024**2)

        try:
            import psutil
            mem = psutil.virtual_memory()
            logging.info("RAM used after training: %dMB", mem.used // (1024 * 1024))
        except ImportError:
            pass

        sys.exit(0)
    except Exception as e:
        import traceback
        print("==== EXCEPTION OCCURRED ====")
        print(traceback.format_exc())
        crash_log_path = os.path.join(os.path.dirname(sys.argv[0]), "fatal_crash.log")
        try:
            crash_log_path = config.get("crash_log_path", crash_log_path)
        except Exception:
            pass
        with open(crash_log_path, "w") as f:
            f.write(traceback.format_exc())
        input("Press Enter to exit...")
        sys.exit(1)

if __name__ == "__main__":
    import sys, json, os

    if "--train" in sys.argv:
        config_index = sys.argv.index("--train") + 1
        config_path = sys.argv[config_index]
        with open(config_path, "r") as f:
            config = json.load(f)
        # Call the right function
        if config.get("in_memory", False):
            inmemory_training_worker(config_path)
        else:
            training_worker()
