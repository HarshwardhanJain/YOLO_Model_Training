from ultralytics import YOLO

# Load the trained YOLO model
model = YOLO(r'D:\Seminar Research - Sem 6th\Second PC\YOLOTrainer\runs\detect\train5\weights\best.pt')

# Predict damages in the video and save the result with boxes and labels drawn
model.predict(
    source=r"ZC-Image-Predictions\videos\Original\input2.mp4",
    project=r"ZC-Image-Predictions\videos\Predicted",
    name="run2",
    save=True,
    conf=0.25,
    line_width=2,
    verbose=True
)

print("Prediction complete. Check the output video with bounding boxes at:")
print(r"ZC-Image-Predictions\videos\Predicted\run2\input2.mp4")
