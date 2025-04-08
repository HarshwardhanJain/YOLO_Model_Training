import os
import cv2

def resize_images(folder, target_size=(640, 640)):
    for filename in os.listdir(folder):
        if filename.endswith(".jpg") or filename.endswith(".png"):  
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Skipping corrupted image: {filename}")
                continue
            
            img_resized = cv2.resize(img, target_size)
            cv2.imwrite(img_path, img_resized)  # Overwrite the image
            print(f"Resized: {filename}")

# Set correct paths to your dataset
train_folder = r"D:\Seminar Research - Sem 6th\YOLOv8\W - Smaller Dataset\images\train"
val_folder = r"D:\Seminar Research - Sem 6th\YOLOv8\W - Smaller Dataset\images\val"

resize_images(train_folder)
resize_images(val_folder)

print("All images resized successfully!")
