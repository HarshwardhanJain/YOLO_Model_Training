# postprocess.py

import numpy as np
import cv2

def draw_detections(frame, detections, class_names=None):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cls = det['class']
        conf = det['conf']
        label = f"{class_names[cls]}" if class_names else f"ID:{cls}"
        label = f"{label} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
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
