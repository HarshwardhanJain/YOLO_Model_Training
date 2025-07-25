# trainer/training_worker.py

def training_worker():
    print("[!] training_worker() started", flush=True)
    try:
        import os, sys, json, logging, torch, traceback
        from datetime import datetime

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
            # Use a safe fallback location for truly early crashes
            with open("early_crash.log", "w") as f:
                f.write("[EARLY CRASH] Training process failed to start:\n")
                f.write(traceback.format_exc())
            print("Early fatal error occurred. See early_crash.log", flush=True)
            sys.exit(1)

        print(f"[Worker] Loading training config: {config_path}", flush=True)

        # Step 2: Load configuration JSON
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
                class_info = config.get("classes", [])
                resume = config.get("resume", False)
                resume_path = config.get("resume_path", "")
        except Exception as e:
            print(f"Failed to load JSON config: {e}", flush=True)
            sys.exit(1)

        model_path = config.get("model_path", "")
        model_file = os.path.basename(model_path).lower()
        model_name, extension = os.path.splitext(model_file)

        # Clean model_name in case of multiple dots (e.g., yolo12x.yaml)
        model_name = model_name.replace(".", "_")

        model_type = "yaml" if extension == ".yaml" else "pt"
        date_today = datetime.now().strftime("%d_%m_%Y")
        run_id = f"{model_name}_{model_type}_{date_today}"
        
        output_dir = os.path.dirname(config_path)

        # Step 3: Setup logging (use per-run log_path and crash_log_path from config)
        os.makedirs(output_dir, exist_ok=True)
        worker_log_path = config.get("log_path", os.path.join(output_dir, f"worker_{run_id}.log"))
        crash_log_path = config.get("crash_log_path", os.path.join(output_dir, f"crash_{run_id}.log"))

        # Patch sys.excepthook for unhandled exceptions (also covers import-time errors)
        import sys
        def excepthook(exc_type, exc_value, exc_traceback):
            with open(crash_log_path, "a", encoding="utf-8") as f:
                f.write("[UNHANDLED EXCEPTION]\n")
                traceback.print_exception(exc_type, exc_value, exc_traceback, file=f)
            print("[Worker] FATAL ERROR. See:", crash_log_path, flush=True)
        sys.excepthook = excepthook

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

            # DataParallel fallback
            if config.get("use_dataparallel", False):
                if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                    model.model = torch.nn.DataParallel(model.model)
                    logging.info("Using DataParallel for multi-GPU training on %d GPUs", torch.cuda.device_count())
                else:
                    logging.warning("Requested DataParallel but insufficient GPUs. Proceeding without DataParallel.")

        except Exception as e:
            logging.error("Failed to load YOLO model: %s", e)
            with open(crash_log_path, "a", encoding="utf-8") as f:
                f.write("[MODEL LOAD ERROR]\n")
                f.write(traceback.format_exc())
            sys.exit(1)

        except Exception as e:
            logging.error("Failed to load YOLO model: %s", e)
            with open(crash_log_path, "a", encoding="utf-8") as f:
                f.write("[MODEL LOAD ERROR]\n")
                f.write(traceback.format_exc())
            sys.exit(1)

        project = os.path.dirname(config["yaml_path"])
        name = "default"

        # Step 6: Split settings into Training vs DataLoader
        dataloader_args = {
            "batch_size": config.get("batch", 1),
            "num_workers": config.get("workers", 1),
            "pin_memory": config.get("pin_memory", False),
            "persistent_workers": config.get("persistent_workers", False),
        }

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

        # Step 7: Training
        try:
            print(f"[DEBUG] model.train() will use data file: {config['yaml_path']}")
            print(f"[DEBUG] File exists? {os.path.isfile(config['yaml_path'])}")
            optimizer_choice = config.get("optimizer", "sgd")
            if config.get("resume", False):
                logging.info("Resuming training: resume=True, model=%s", config["model_path"])
                model.train(
                    data=os.path.abspath(config["yaml_path"]),
                    project=project,
                    name=name,
                    exist_ok=True,
                    optimizer=optimizer_choice,
                    resume=True,
                    **{k: v for k, v in yolo_params.items() if k != "name"}
                )
            else:
                model.train(
                    data=os.path.abspath(config["yaml_path"]),
                    project=project,
                    name=name,
                    exist_ok=True,
                    optimizer=optimizer_choice,
                    **{k: v for k, v in yolo_params.items() if k != "name"}
                )
        except Exception:
            logging.error("Training failed:\n%s", traceback.format_exc())
            with open(crash_log_path, "a", encoding="utf-8") as f:
                f.write("[TRAINING FAILURE]\n")
                f.write(traceback.format_exc())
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
    except Exception:
        import traceback
        # Even outer crash uses per-run crash_log_path if config loaded, else fallback.
        crash_log_path = None
        try:
            config_path = None
            for arg in sys.argv:
                if arg.endswith(".json") and os.path.isfile(arg):
                    config_path = arg
                    break
            if config_path:
                with open(config_path, "r") as f:
                    config = json.load(f)
                    crash_log_path = config.get("crash_log_path")
        except Exception:
            pass
        if not crash_log_path:
            crash_log_path = "fatal_crash.log"
        with open(crash_log_path, "a", encoding="utf-8") as f:
            f.write("[FATAL EXCEPTION]\n")
            f.write(traceback.format_exc())
        print("==== FATAL EXCEPTION OCCURRED ====")
        print(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    import sys, json

    if "--train" in sys.argv:
        config_index = sys.argv.index("--train") + 1
        config_path = sys.argv[config_index]
        with open(config_path, "r") as f:
            config = json.load(f)
            training_worker()
