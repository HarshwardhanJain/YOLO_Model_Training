import time
import torch
from ultralytics import YOLO

model = YOLO(r'D:\Seminar Research - Sem 6th\Second PC\YOLOTrainer\runs\detect\train5\weights\best.pt')
img = r'D:\Seminar Research - Sem 6th\YOLOv8\W-Smaller-Dataset\images\train\Japan_002448.jpg'

_ = model(img)
if torch.cuda.is_available():
    torch.cuda.synchronize()

num_runs = 20
times = []

for _ in range(num_runs):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.time()
    _ = model(img)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end_time = time.time()
    times.append(end_time - start_time)

avg_time = sum(times) / len(times)
std_time = (sum((x - avg_time)**2 for x in times) / len(times))**0.5

print(f"Average inference time: {avg_time:.4f} s ± {std_time:.4f} s")
