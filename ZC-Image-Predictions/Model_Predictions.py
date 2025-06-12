from ultralytics import YOLO
import cv2

model = YOLO(r'D:\Seminar Research - Sem 6th\Second PC\YOLOTrainer\runs\detect\train5\weights\best.pt')

results = model(r'D:\Seminar Research - Sem 6th\YOLOv8\W-Smaller-Dataset\images\train\Japan_002448.jpg')

rendered_img = results[0].plot()

cv2.imwrite(r'ZC-Image-Predictions\predicted_images\predicted_2.jpg', rendered_img)
