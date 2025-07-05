import os
import cv2
import time
import numpy as np
from collections import Counter

MODEL_PATH = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model\best.engine"
INPUT_WIDTH, INPUT_HEIGHT = 640, 640
IRIUN_DEVICE_INDEX = 0
CONFIDENCE_THRESHOLD = 0.2
IOU_THRESHOLD = 0.1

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

def is_engine(path): return path.lower().endswith(".engine")
def is_onnx(path):   return path.lower().endswith(".onnx")
def is_pt(path):     return path.lower().endswith(".pt")

def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls = det['class']
        conf = det['conf']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{cls} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame

# -------------------- ENGINE INFERENCE ---------------------
def engine_inference(engine_path):
    import pycuda.driver as cuda
    import pycuda.autoinit
    import tensorrt as trt

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    def load_engine(engine_path):
        with open(engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
            return runtime.deserialize_cuda_engine(f.read())

    def preprocess_image(frame):
        img = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # CHW
        img = np.expand_dims(img, axis=0)
        return img

    # --- Updated to always use (N, 6) if possible ---
    def postprocess_output(output, threshold=CONFIDENCE_THRESHOLD):
        # Ultralytics TensorRT engine exports (1, 300, 6) or (300, 6)
        arr = output
        if arr.ndim == 3 and arr.shape[0] == 1:   # (1, 300, 6)
            arr = arr[0]
        if arr.shape[-1] != 6:
            arr = arr.reshape(-1, 6)
        # Remove NaN, inf, invalid boxes, apply confidence threshold
        arr = arr[~np.isnan(arr).any(axis=1)]
        arr = arr[~np.isinf(arr).any(axis=1)]
        arr = arr[(arr[:,2]>arr[:,0]) & (arr[:,3]>arr[:,1])]
        arr = arr[(arr[:,0]>=0) & (arr[:,1]>=0) & (arr[:,2]<=INPUT_WIDTH) & (arr[:,3]<=INPUT_HEIGHT)]
        arr = arr[(arr[:,4] > threshold) & (arr[:,4] <= 1.0)]
        detections = []
        for box in arr:
            x1, y1, x2, y2, conf, cls_id = box
            detections.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'conf': float(conf),
                'class': int(cls_id)
            })
        return detections

    def compute_iou(box, boxes):
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        inter_area = np.maximum(0, x2 - x1 + 1) * np.maximum(0, y2 - y1 + 1)
        box_area = (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
        boxes_area = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
        union_area = box_area + boxes_area - inter_area
        return inter_area / (union_area + 1e-6)

    def nms(detections, iou_threshold=IOU_THRESHOLD):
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
            ious = np.zeros_like(same_class, dtype=np.float32)
            if same_class.any():
                ious[same_class] = compute_iou(dets[i, :4], dets[idxs[1:][same_class], :4])
            idxs = idxs[1:][~((ious > iou_threshold) & same_class)]
        return [detections[i] for i in keep]

    print(f"Loading TensorRT engine: {engine_path}")
    engine = load_engine(engine_path)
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

    cap = cv2.VideoCapture(IRIUN_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"Cannot open webcam device {IRIUN_DEVICE_INDEX}")
        return

    print(f"Webcam initialized at {INPUT_WIDTH}x{INPUT_HEIGHT}")
    fps_history = []
    window_name = "YOLO Inference - Press q to quit"

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        img = preprocess_image(frame)
        np.copyto(h_input, img.ravel())
        cuda.memcpy_htod(d_input, h_input)
        context.execute_v2(bindings)
        cuda.memcpy_dtoh(h_output, d_output)

        # Adapt output shape for postprocessing
        out = h_output.reshape(output_shape)
        detections = postprocess_output(out, threshold=CONFIDENCE_THRESHOLD)
        detections = nms(detections, iou_threshold=IOU_THRESHOLD)

        draw_detections(frame, detections)
        cv2.putText(frame, f"Confidence > {CONFIDENCE_THRESHOLD}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        inference_time = (time.time() - start) * 1000
        fps = 1000 / inference_time if inference_time > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        print(f"Frame: {INPUT_WIDTH}x{INPUT_HEIGHT} | Detections: {len(detections)} | Inference: {inference_time:.1f} ms | Avg FPS: {avg_fps:.1f}")
        class_counts = Counter([d['class'] for d in detections])
        if class_counts:
            print(" Detected class counts:", dict(class_counts))

        cv2.imshow(window_name, frame)
        set_always_on_top(window_name)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---------------- YOLO (PT/ONNX) INFERENCE ------------------
def ultralytics_inference(model_path):
    import torch
    from ultralytics import YOLO
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} for model: {model_path}")

    model = YOLO(model_path)
    if is_pt(model_path):
        model.to(device)

    cap = cv2.VideoCapture(IRIUN_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"Cannot open webcam device {IRIUN_DEVICE_INDEX}")
        return

    print(f"Webcam initialized at {INPUT_WIDTH}x{INPUT_HEIGHT}")
    fps_history = []
    window_name = "YOLO Inference - Press q to quit"

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        frame_resized = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))

        if is_pt(model_path):
            results = model(frame_resized, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
        else:
            results = model.predict(frame_resized, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, device=0 if device == "cuda" else "cpu")

        annotated_frame = results[0].plot()
        boxes = results[0].boxes
        num_detections = len(boxes) if boxes is not None else 0
        classes = [int(box.cls.cpu()) for box in boxes] if boxes is not None else []
        class_counts = Counter(classes)

        inference_time = (time.time() - start) * 1000
        fps = 1000 / inference_time if inference_time > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        print(f"Frame: {INPUT_WIDTH}x{INPUT_HEIGHT} | Detections: {num_detections} | Inference: {inference_time:.1f} ms | Avg FPS: {avg_fps:.1f}")

        if num_detections > 0:
            print(" Detected classes and counts:", dict(class_counts))

        cv2.imshow(window_name, annotated_frame)
        set_always_on_top(window_name)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ------------------------ MAIN -------------------------
if __name__ == "__main__":
    if is_engine(MODEL_PATH):
        engine_inference(MODEL_PATH)
    elif is_pt(MODEL_PATH) or is_onnx(MODEL_PATH):
        ultralytics_inference(MODEL_PATH)
    else:
        raise ValueError("Unsupported model format: must be .pt, .onnx, or .engine")
