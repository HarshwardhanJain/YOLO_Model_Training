import os
import xml.etree.ElementTree as ET

# Define the class mappings
CLASS_MAPPING = {
    "D00": 0, "D01": 1, "D10": 2, "D11": 3,
    "D20": 4, "D40": 5, "D43": 6, "D44": 7
}

def convert_xml_to_yolo(xml_folder, txt_folder):
    if not os.path.exists(txt_folder):
        os.makedirs(txt_folder)

    for xml_file in os.listdir(xml_folder):
        if not xml_file.endswith(".xml"):
            continue
        
        xml_path = os.path.join(xml_folder, xml_file)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        image_filename = root.find("filename").text
        image_name = os.path.splitext(image_filename)[0]
        
        width = int(root.find("size/width").text)
        height = int(root.find("size/height").text)
        
        txt_file_path = os.path.join(txt_folder, f"{image_name}.txt")
        
        with open(txt_file_path, "w") as txt_file:
            for obj in root.findall("object"):
                class_name = obj.find("name").text
                if class_name not in CLASS_MAPPING:
                    continue  # Skip if class is not in mapping
                
                class_id = CLASS_MAPPING[class_name]
                bbox = obj.find("bndbox")
                xmin = int(float(bbox.find("xmin").text))
                ymin = int(float(bbox.find("ymin").text))
                xmax = int(float(bbox.find("xmax").text))
                ymax = int(float(bbox.find("ymax").text))
                
                # Convert to YOLO format (x_center, y_center, width, height)
                x_center = (xmin + xmax) / 2.0 / width
                y_center = (ymin + ymax) / 2.0 / height
                bbox_width = (xmax - xmin) / width
                bbox_height = (ymax - ymin) / height
                
                # Write in YOLO format
                txt_file.write(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")

    print("Conversion completed successfully!")

# Example usage
xml_folder = "labels_XML-2"  # Folder containing XML files
txt_folder = "RDD2022\labels"       # Folder to save YOLO TXT files
convert_xml_to_yolo(xml_folder, txt_folder)
