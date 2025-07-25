from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"e:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLO-Output-2\output_model_1\runs\20250703_202311_110073_yolo11x\weights\last.pt")
    model.train(resume=True)
