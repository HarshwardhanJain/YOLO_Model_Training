# pipeline.py

import cv2
import time
from collections import Counter
import numpy as np
from config import (
    IRIUN_DEVICE_INDEX, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    CLASS_NAMES, RESULT_CSV, DEDUP_METHOD
)
from model_utils import detect_model_type, get_model_input_size, load_engine_if_needed
from video_utils import set_always_on_top, get_geotag
from postprocess import draw_detections, engine_postprocess_output, engine_nms

logged_detection_signatures = set()
prev_rows = None

def run_inference(model_path):
    global prev_rows
    model_type = detect_model_type(model_path)
    if model_type == "unknown":
        raise ValueError("Unsupported model format: must be .pt, .onnx, or .engine")

    input_w, input_h = get_model_input_size(model_path, model_type)
    if not input_w or not input_h or input_w < 10 or input_h < 10:
        input_w, input_h = 640, 640

    cap = cv2.VideoCapture(IRIUN_DEVICE_INDEX)
    if not cap.isOpened():
        print(f"Cannot open webcam device {IRIUN_DEVICE_INDEX}")
        return

    window_name = f"{model_type.upper()} YOLO Inference - Press q to quit"
    model, engine_ctx = load_engine_if_needed(model_type, model_path, input_w, input_h)
    fps_history = []
    frame_num = 0

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1
        frame_resized = cv2.resize(frame, (input_w, input_h))
        rows_to_write, annotated_frame = predict_on_frame(
            model_type, model, engine_ctx, frame_resized, frame_num, CLASS_NAMES, window_name
        )

        logged, prev_rows = deduplicate_and_log(
            rows_to_write, logged_detection_signatures, prev_rows
        )
        if not logged:
            continue

        num_detections = len(rows_to_write)
        classes = [r[5] for r in rows_to_write]
        class_counts = Counter(classes)

        inference_time = (time.time() - start) * 1000
        fps = 1000 / inference_time if inference_time > 0 else 0
        fps_history.append(fps)
        if len(fps_history) > 10:
            fps_history.pop(0)
        avg_fps = sum(fps_history) / len(fps_history)

        print(
            f"Frame: {input_w}x{input_h} | Detections: {num_detections} "
            f"| Inference: {inference_time:.1f} ms | Avg FPS: {avg_fps:.1f}"
        )
        if num_detections > 0:
            print(" Detected classes and counts:", dict(class_counts))

        cv2.imshow(window_name, annotated_frame)
        set_always_on_top(window_name)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def predict_on_frame(model_type, model, engine_ctx, frame, frame_num, class_names, window_name):
    from datetime import datetime

    rows = []
    annotated_frame = frame.copy()

    if model_type in ("pt", "onnx"):
        import torch
        results = (
            model(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD)
            if model_type == "pt"
            else model.predict(
                frame,
                conf=CONFIDENCE_THRESHOLD,
                iou=IOU_THRESHOLD,
                device=0 if torch.cuda.is_available() else "cpu",
            )
        )
        boxes = results[0].boxes
        annotated_frame = results[0].plot()
        if boxes is not None and len(boxes) > 0:
            for idx, box in enumerate(boxes):
                cls_id = int(box.cls.cpu())
                class_name = class_names.get(cls_id, str(cls_id))
                conf = float(box.conf.cpu())
                xyxy = [int(x) for x in box.xyxy[0].cpu().tolist()]
                lat, long = get_geotag()
                now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                rows.append([
                    now, frame_num, idx, lat, long,
                    cls_id, class_name, conf,
                    xyxy[0], xyxy[1], xyxy[2], xyxy[3],
                    model_type, frame.shape[1], frame.shape[0]
                ])
    elif model_type == "engine":
        import pycuda.driver as cuda
        h_input, h_output, d_input, d_output, bindings, context, output_shape = engine_ctx
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        np.copyto(h_input, img.ravel())
        cuda.memcpy_htod(d_input, h_input)
        context.execute_v2(bindings)
        cuda.memcpy_dtoh(h_output, d_output)
        out = h_output.reshape(output_shape)
        detections = engine_postprocess_output(out, CONFIDENCE_THRESHOLD, (frame.shape[1], frame.shape[0]))
        detections = engine_nms(detections, IOU_THRESHOLD)
        annotated_frame = draw_detections(frame, detections, CLASS_NAMES)
        if detections:
            for idx, det in enumerate(detections):
                cls_id = det['class']
                class_name = class_names.get(cls_id, str(cls_id))
                conf = det['conf']
                x1, y1, x2, y2 = det['bbox']
                lat, long = get_geotag()
                now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                rows.append([
                    now, frame_num, idx, lat, long,
                    cls_id, class_name, conf,
                    x1, y1, x2, y2,
                    model_type, frame.shape[1], frame.shape[0]
                ])
    return rows, annotated_frame

def deduplicate_and_log(rows_to_write, logged_detection_signatures, prev_rows):
    from logging_utils import log_detections_to_csv
    from deduplication_utils import (
        signature_bbox_rounding,
        signature_class_count,
        signature_confidence_rounded,
        signature_iou,
    )
    from config import RESULT_CSV, DEDUP_METHOD

    # None: always log, no dedup
    if DEDUP_METHOD == "none":
        if not rows_to_write:
            return False, prev_rows
        for r in rows_to_write:
            r.append("none")
        log_detections_to_csv(rows_to_write, RESULT_CSV)
        return True, prev_rows

    if DEDUP_METHOD == "bbox":
        detection_signature = signature_bbox_rounding(rows_to_write, rounding=10)
    elif DEDUP_METHOD == "class_count":
        detection_signature = signature_class_count(rows_to_write)
    elif DEDUP_METHOD == "conf_rounded":
        detection_signature = signature_confidence_rounded(rows_to_write, conf_round=1)
    elif DEDUP_METHOD == "iou":
        if not signature_iou(rows_to_write, prev_rows, iou_thresh=0.7) or not rows_to_write:
            return False, prev_rows
        detection_signature = "iou_based"
        for r in rows_to_write:
            r.append(str(detection_signature))
        log_detections_to_csv(rows_to_write, RESULT_CSV)
        prev_rows = rows_to_write
        return True, prev_rows
    else:
        detection_signature = None

    if detection_signature in logged_detection_signatures or not rows_to_write:
        return False, prev_rows

    for r in rows_to_write:
        r.append(str(detection_signature))

    log_detections_to_csv(rows_to_write, RESULT_CSV)
    logged_detection_signatures.add(detection_signature)
    return True, prev_rows
