# logging_utils.py

import os
import csv

def log_detections_to_csv(rows, csv_path):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow([
                "timestamp", "frame_number", "detection_index", "geotag_lat", "geotag_long",
                "class_id", "class_name", "confidence",
                "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                "model_type", "img_width", "img_height",
                "detection_signature"
            ])
        writer.writerows(rows)
