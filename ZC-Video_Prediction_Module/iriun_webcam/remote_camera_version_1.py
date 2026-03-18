import os
import cv2
import time
import numpy as np
import csv
from collections import Counter
from datetime import datetime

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

def set_always_on_top(window_name):
    try:
        import win32gui
        import win32con
        hwnd = win32gui.FindWindow(None, window_name)
        if hwnd:
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0,0,0,0,
                                  win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
    except Exception:
        pass

def detect_model_type(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".engine":
        return "engine"
    elif ext == ".onnx":
        return "onnx"
    elif ext == ".pt":
        return "pt"
    return "unknown"

def get_input_size_engine(engine_path):
    import tensorrt as trt
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
        shape = engine.get_binding_shape(0)
        return int(shape[3]), int(shape[2])

def get_input_size_onnx(onnx_path):
    import onnx
    model = onnx.load(onnx_path)
    dims = model.graph.input[0].type.tensor_type.shape.dim
    shape = []
    for d in dims:
        # Use dim_value if set, else fallback to None
        val = d.dim_value if d.HasField("dim_value") else None
        shape.append(val)
    # Typical: (batch, 3, h, w) for YOLO; want h, w
    # Check for valid shape
    if len(shape) == 4:
        # look for last two dims; must be positive int
        h = shape[2] if shape[2] and shape[2] > 0 else 640
        w = shape[3] if shape[3] and shape[3] > 0 else 640
        return int(w), int(h)
    return 640, 640

def get_input_size_pt(pt_path):
    try:
        from ultralytics import YOLO
        model = YOLO(pt_path)
        imgsz = None
        if hasattr(model, "model") and hasattr(model.model, "args"):
            args = model.model.args
            if "imgsz" in args and args["imgsz"]:
                imgsz = args["imgsz"]
        if imgsz is not None:
            if isinstance(imgsz, (tuple, list)) and len(imgsz) == 2:
                return int(imgsz[0]), int(imgsz[1])
            elif isinstance(imgsz, int):
                return imgsz, imgsz
    except Exception:
        pass
    return 640, 640

def get_model_input_size(path, model_type):
    if model_type == "engine":
        return get_input_size_engine(path)
    elif model_type == "onnx":
        return get_input_size_onnx(path)
    elif model_type == "pt":
        return get_input_size_pt(path)
    else:
        return 640, 640

def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls = det['class']
        conf = det['conf']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{cls} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame

def postprocess_output_ultralytics(boxes):
    if boxes is None:
        return [], []
    classes = [int(box.cls.cpu()) for box in boxes]
    return classes, len(boxes)

def engine_postprocess_output(output, conf_thres, input_shape):
    arr = output
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape[-1] != 6:
        arr = arr.reshape(-1, 6)
    arr = arr[~np.isnan(arr).any(axis=1)]
    arr = arr[~np.isinf(arr).any(axis=1)]
    arr = arr[(arr[:,2]>arr[:,0]) & (arr[:,3]>arr[:,1])]
    arr = arr[(arr[:,0]>=0) & (arr[:,1]>=0) & (arr[:,2]<=input_shape[0]) & (arr[:,3]<=input_shape[1])]
    arr = arr[(arr[:,4] > conf_thres) & (arr[:,4] <= 1.0)]
    detections = []
    for box in arr:
        x1, y1, x2, y2, conf, cls_id = box
        detections.append({
            'bbox': [int(x1), int(y1), int(x2), int(y2)],
            'conf': float(conf),
            'class': int(cls_id)
        })
    return detections

def engine_nms(detections, iou_threshold):
    if not detections:
        return []
    dets = np.array([d['bbox'] + [d['conf'], d['class']] for d in detections])
    scores = dets[:, 4]
    classes = dets[:, 5]
    keep = []
    idxs = scores.argsort()[::-1]
    while len(idxs) > 0:
        i = idxs[0]
        keep.append(int(i))
        if len(idxs) == 1:
            break
        same_class = (classes[idxs[1:]] == classes[i])
        if same_class.any():
            box = dets[i, :4]
            boxes = dets[idxs[1:][same_class], :4]
            x1 = np.maximum(box[0], boxes[:, 0])
            y1 = np.maximum(box[1], boxes[:, 1])
            x2 = np.minimum(box[2], boxes[:, 2])
            y2 = np.minimum(box[3], boxes[:, 3])
            inter_area = np.maximum(0, x2 - x1 + 1) * np.maximum(0, y2 - y1 + 1)
            box_area = (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
            boxes_area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
            union_area = box_area + boxes_area - inter_area
            ious = inter_area / (union_area + 1e-6)
        else:
            ious = np.array([])
        remove = np.zeros(len(idxs)-1, dtype=bool)
        if same_class.any():
            remove[same_class] = (ious > iou_threshold)
        idxs = idxs[1:][~remove]
    return [detections[i] for i in keep]

def log_detections_to_csv(rows, csv_path):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow([
                "timestamp", "frame_number", "detection_index", "geotag_lat", "geotag_long",
                "class_id", "class_name", "confidence",
                "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                "model_type", "img_width", "img_height"
            ])
        writer.writerows(rows)

def get_geotag():
    # If you have a way to get GPS, implement here.
    # Placeholder: return "N/A", "N/A"
    return "N/A", "N/A"

def main_inference(model_path):
    model_type = detect_model_type(model_path)
    if model_type == "unknown":
        raise ValueError("Unsupported model format: must be .pt, .onnx, or .engine")

    input_w, input_h = get_model_input_size(model_path, model_type)
    print(f"Detected {model_type.upper()} model. Input size: {input_w}x{input_h}")
    if not input_w or not input_h or input_w < 10 or input_h < 10:
        print("Warning: Model input size invalid or dynamic, defaulting to 640x640")
        input_w, input_h = 640, 640

    cap = cv2.VideoCapture(IRIUN_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"Cannot open webcam device {IRIUN_DEVICE_INDEX}")
        return

    window_name = f"{model_type.upper()} YOLO Inference - Press q to quit"
    fps_history = []
    frame_num = 0

    if model_type in ("pt", "onnx"):
        import torch
        from ultralytics import YOLO
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using {device} for model: {model_path}")
        model = YOLO(model_path)
        if model_type == "pt":
            model.to(device)
    elif model_type == "engine":
        import pycuda.driver as cuda
        import pycuda.autoinit
        import tensorrt as trt
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        def load_engine(path):
            with open(path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
                return runtime.deserialize_cuda_engine(f.read())
        engine = load_engine(model_path)
        context = engine.create_execution_context()
        input_binding_idx = engine.get_binding_index(engine[0])
        output_binding_idx = engine.get_binding_index(engine[1])
        input_shape = engine.get_binding_shape(input_binding_idx)
        output_shape = engine.get_binding_shape(output_binding_idx)
        input_size = trt.volume(input_shape)
        output_size = trt.volume(output_shape)
        input_dtype = trt.nptype(engine.get_binding_dtype(input_binding_idx))
        output_dtype = trt.nptype(engine.get_binding_dtype(output_binding_idx))
        h_input = cuda.pagelocked_empty(input_size, input_dtype)
        h_output = cuda.pagelocked_empty(output_size, output_dtype)
        d_input = cuda.mem_alloc(h_input.nbytes)
        d_output = cuda.mem_alloc(h_output.nbytes)
        bindings = [int(d_input), int(d_output)]

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_num += 1
        frame_resized = cv2.resize(frame, (input_w, input_h))
        rows_to_write = []

        if model_type == "pt":
            results = model(frame_resized, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
            boxes = results[0].boxes
            annotated_frame = results[0].plot()
            if boxes is not None and len(boxes) > 0:
                for idx, box in enumerate(boxes):
                    cls_id = int(box.cls.cpu())
                    class_name = CLASS_NAMES.get(cls_id, str(cls_id))
                    conf = float(box.conf.cpu())
                    xyxy = [int(x) for x in box.xyxy[0].cpu().tolist()]
                    lat, long = get_geotag()
                    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    rows_to_write.append([
                        now, frame_num, idx, lat, long,
                        cls_id, class_name, conf,
                        xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                        model_type, input_w, input_h
                    ])
        elif model_type == "onnx":
            import torch
            results = model.predict(frame_resized, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, device=0 if torch.cuda.is_available() else "cpu")
            boxes = results[0].boxes
            annotated_frame = results[0].plot()
            if boxes is not None and len(boxes) > 0:
                for idx, box in enumerate(boxes):
                    cls_id = int(box.cls.cpu())
                    class_name = CLASS_NAMES.get(cls_id, str(cls_id))
                    conf = float(box.conf.cpu())
                    xyxy = [int(x) for x in box.xyxy[0].cpu().tolist()]
                    lat, long = get_geotag()
                    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    rows_to_write.append([
                        now, frame_num, idx, lat, long,
                        cls_id, class_name, conf,
                        xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                        model_type, input_w, input_h
                    ])
        elif model_type == "engine":
            img = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))
            img = np.expand_dims(img, axis=0)
            np.copyto(h_input, img.ravel())
            import pycuda.driver as cuda
            cuda.memcpy_htod(d_input, h_input)
            context.execute_v2(bindings)
            cuda.memcpy_dtoh(h_output, d_output)
            out = h_output.reshape(output_shape)
            detections = engine_postprocess_output(out, CONFIDENCE_THRESHOLD, (input_w, input_h))
            detections = engine_nms(detections, IOU_THRESHOLD)
            annotated_frame = draw_detections(frame_resized, detections)
            if detections:
                for idx, det in enumerate(detections):
                    cls_id = det['class']
                    class_name = CLASS_NAMES.get(cls_id, str(cls_id))
                    conf = det['conf']
                    x1, y1, x2, y2 = det['bbox']
                    lat, long = get_geotag()
                    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    rows_to_write.append([
                        now, frame_num, idx, lat, long,
                        cls_id, class_name, conf,
                        x1, y1, x2, y2,
                        model_type, input_w, input_h
                    ])

        if rows_to_write:
            log_detections_to_csv(rows_to_write, RESULT_CSV)

        num_detections = len(rows_to_write)
        classes = [r[5] for r in rows_to_write]
        class_counts = Counter(classes)

        inference_time = (time.time() - start) * 1000
        fps = 1000 / inference_time if inference_time > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        print(f"Frame: {input_w}x{input_h} | Detections: {num_detections} | Inference: {inference_time:.1f} ms | Avg FPS: {avg_fps:.1f}")
        if num_detections > 0:
            print(" Detected classes and counts:", dict(class_counts))

        cv2.imshow(window_name, annotated_frame)
        set_always_on_top(window_name)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_inference(MODEL_PATH)
