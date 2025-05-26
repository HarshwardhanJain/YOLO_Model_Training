# 🛣️ Road Damage Detection using YOLO

An AI-based system to detect and classify road damage using computer vision, deep learning (YOLOv8–YOLOv12), and drone-assisted imagery. Includes dataset tools, training scripts, a GUI for configuration, and an installer for deployment.

---

## 🚀 Features

- Detect road damage using YOLOv8–YOLOv12 models  
- Auto dataset validation, resizing, and splitting  
- GUI for model selection, training control, and logging  
- NSIS-based installer with Python and CUDA dependency checks  
- Multiprocessing support for simultaneous training  

---

## 🗂️ Folder Structure

| Folder                       | Purpose                                      |
|------------------------------|----------------------------------------------|
| `X-Validating-Dataset/`      | Corrupt checker, class validation, GPU test |
| `Y-Manipulate-Dataset/`      | Resize, train/val/test split, XML-to-TXT     |
| `Z-Main/`                    | Main training launcher, configs, weights     |
| `ZA-GUI-Script/`             | PyQt6 GUI + build spec                       |
| `ZB-YOLO-Trainer-Installer/` | NSIS script and `.pt` files                  |

---

## ⚙️ Tech Stack

- **Language**: Python 3.11  
- **Libraries**: PyTorch, Ultralytics YOLO, OpenCV, PyQt6  
- **GUI**: PyQt6 Designer  
- **Installer**: NSIS  
- **Environment**: CUDA 11.8 (GPU support)

---

## 📦 Installation & Usage

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/road-damage-detection.git
   cd road-damage-detection
   ```

2. **Prepare your dataset in YOLO format**

3. **Run the GUI**

   ```bash
   python ZA-GUI-Script/GUI_Code.py
   ```

4. **(Optional) Build the installer**

   ```bash
   makensis ZB-YOLO-Trainer-Installer/YOLO_Trainer.nsi
   ```

---

## ✅ Project Status

- ✔ Dataset tools complete  
- ✔ GUI functional  
- ✔ Installer working  
- ⏳ Real-time drone integration in progress  

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://docs.ultralytics.com)  
- [PyQt6 Docs](https://doc.qt.io/qtforpython)  
- [NSIS Installer](https://nsis.sourceforge.io)  

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
