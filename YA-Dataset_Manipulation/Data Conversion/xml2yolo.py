import os
from PIL import Image
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

image_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\pothole 1\images"
xml_dir = r"E:\YOLO-Quick-Setup\New-April-21-25-Installer\pothole 1\annotations"

def png_to_jpg(fname):
    if fname.lower().endswith(".png"):
        base = os.path.splitext(fname)[0]
        png_path = os.path.join(image_dir, fname)
        jpg_path = os.path.join(image_dir, base + ".jpg")
        img = Image.open(png_path).convert("RGB")
        img.save(jpg_path, "JPEG")
        os.remove(png_path)

def xml_to_yolo(fname):
    if not fname.lower().endswith(".jpg"):
        return
    base = os.path.splitext(fname)[0]
    xml_path = os.path.join(xml_dir, base + ".xml")
    if not os.path.exists(xml_path):
        return
    img_path = os.path.join(image_dir, fname)
    img = Image.open(img_path)
    iw, ih = img.size
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.findall("object"):
        xml_box = obj.find("bndbox")
        xmin = float(xml_box.find("xmin").text)
        ymin = float(xml_box.find("ymin").text)
        xmax = float(xml_box.find("xmax").text)
        ymax = float(xml_box.find("ymax").text)
        x_center = (xmin + xmax) / 2 / iw
        y_center = (ymin + ymax) / 2 / ih
        w = (xmax - xmin) / iw
        h = (ymax - ymin) / ih
        lines.append(f"0 {x_center} {y_center} {w} {h}")
    txt_filename = base + ".txt"
    txt_path = os.path.join(xml_dir, txt_filename)
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))
    os.remove(xml_path)
    # Remove accidentally created txt in image_dir (if it exists)
    txt_path_in_image = os.path.join(image_dir, txt_filename)
    if os.path.exists(txt_path_in_image):
        os.remove(txt_path_in_image)

png_files = [f for f in os.listdir(image_dir) if f.lower().endswith(".png")]
with ThreadPoolExecutor() as executor:
    list(tqdm(executor.map(png_to_jpg, png_files), total=len(png_files), desc="Converting PNG to JPG"))

jpg_files = [f for f in os.listdir(image_dir) if f.lower().endswith(".jpg")]
with ThreadPoolExecutor() as executor:
    list(tqdm(executor.map(xml_to_yolo, jpg_files), total=len(jpg_files), desc="Converting XML to YOLO"))
