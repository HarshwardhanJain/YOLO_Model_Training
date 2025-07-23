from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO-Output-2\yolo12x_yaml_16_07_2025_18_21_04\runs\yolo12x_yaml_16_07_2025\weights\last.pt")
    model.train(resume=True)
