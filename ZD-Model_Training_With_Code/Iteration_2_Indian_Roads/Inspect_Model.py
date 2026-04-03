from ultralytics import YOLO

model_path = r"F:\Seminar Research - Sem 6th\latest_train_model\best.pt"

model = YOLO(model_path)

print("=" * 60)
print("CLASSES")
print("=" * 60)
print(f"  nc     : {model.model.nc}")
print(f"  names  : {model.names}")

print("\n" + "=" * 60)
print("MODEL ARCHITECTURE")
print("=" * 60)
print(f"  type   : {type(model.model).__name__}")
print(f"  task   : {model.task}")

print("\n" + "=" * 60)
print("TRAINING ARGS (from checkpoint)")
print("=" * 60)
args = {}
raw = getattr(model.model, 'args', None)
if raw is not None:
    args = dict(raw) if isinstance(raw, dict) else dict(vars(raw)) if hasattr(raw, '__dict__') else {k: getattr(raw, k) for k in dir(raw) if not k.startswith('_')}
if not args and hasattr(model, 'ckpt') and model.ckpt:
    args = dict(model.ckpt.get('train_args', model.ckpt.get('args', {})))

keys_of_interest = [
    'imgsz', 'batch', 'epochs', 'lr0', 'lrf', 'momentum',
    'weight_decay', 'optimizer', 'cos_lr', 'patience',
    'augment', 'mosaic', 'mixup', 'fliplr', 'flipud',
    'hsv_h', 'hsv_s', 'hsv_v', 'shear', 'perspective',
    'box', 'cls', 'dfl', 'amp', 'cache', 'freeze',
    'close_mosaic', 'warmup_epochs', 'warmup_momentum', 'warmup_bias_lr',
]

if args:
    for k in keys_of_interest:
        if k in args:
            print(f"  {k:<20}: {args[k]}")
    print("\n  -- Full args dump --")
    for k, v in sorted(args.items()):
        print(f"  {k:<20}: {v}")
else:
    print("  (no training args found in checkpoint)")

print("\n" + "=" * 60)
print("CHECKPOINT METADATA")
print("=" * 60)
if hasattr(model, 'ckpt') and model.ckpt:
    for k, v in model.ckpt.items():
        if k not in ('model', 'ema', 'optimizer', 'updates'):  # skip large tensors
            print(f"  {k:<20}: {v}")
else:
    print("  (no checkpoint metadata accessible)")
