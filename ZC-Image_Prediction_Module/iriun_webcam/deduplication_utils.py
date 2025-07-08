# deduplication_utils.py

from collections import Counter

def signature_bbox_rounding(rows_to_write, rounding=10):
    """Build detection signature by rounding bboxes to nearest N pixels."""
    return tuple(
        sorted((
            r[5],  # class_id
            int(round(r[8], -1 * len(str(rounding-1)))),  # bbox_x1
            int(round(r[9], -1 * len(str(rounding-1)))),  # bbox_y1
            int(round(r[10], -1 * len(str(rounding-1)))), # bbox_x2
            int(round(r[11], -1 * len(str(rounding-1))))  # bbox_y2
        ) for r in rows_to_write)
    )

def signature_confidence_rounded(rows_to_write, conf_round=1):
    """Build detection signature using class, rounded bbox, and rounded confidence."""
    return tuple(
        sorted((
            r[5],
            int(round(r[8], -1)),
            int(round(r[9], -1)),
            int(round(r[10], -1)),
            int(round(r[11], -1)),
            round(float(r[7]), conf_round)  # confidence, rounded
        ) for r in rows_to_write)
    )

def signature_class_count(rows_to_write):
    """Build detection signature as a tuple of (class_id, count)."""
    class_ids = [r[5] for r in rows_to_write]
    counter = Counter(class_ids)
    return tuple(sorted(counter.items()))

def signature_iou(new_rows, prev_rows, iou_thresh=0.7):
    """Deduplicate based on IoU overlap; returns True if new set is different enough."""
    def iou(boxA, boxB):
        # box: [x1, y1, x2, y2]
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
        boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
        boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
        iou_val = interArea / float(boxAArea + boxBArea - interArea + 1e-8)
        return iou_val
    if prev_rows is None or not prev_rows:
        return True  # Always different if nothing before
    # For each new box, check max IoU with any previous box
    new_boxes = [ [r[8], r[9], r[10], r[11]] for r in new_rows ]
    prev_boxes = [ [r[8], r[9], r[10], r[11]] for r in prev_rows ]
    for box in new_boxes:
        if not any(iou(box, pbox) > iou_thresh for pbox in prev_boxes):
            return True  # New box with no strong match: new scenario
    return False  # All boxes matched
