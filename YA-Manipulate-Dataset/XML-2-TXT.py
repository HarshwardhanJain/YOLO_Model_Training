import os
import xml.etree.ElementTree as ET

# Define the class mappings
CLASS_MAPPING = {
    "D00": 0, "D01": 1, "D10": 2, "D11": 3,
    "D20": 4, "D40": 5, "D43": 6, "D44": 7
}

def convert_xml_to_yolo(xml_folder, txt_folder):
    # Ensure the destination folder exists.
    if not os.path.exists(txt_folder):
        os.makedirs(txt_folder)
    
    # Resolve absolute paths for proper comparison.
    xml_folder_abs = os.path.abspath(xml_folder)
    txt_folder_abs = os.path.abspath(txt_folder)
    
    # Recursively traverse the XML folder.
    for current_dir, subdirs, files in os.walk(xml_folder_abs):
        # Skip the folder that is used to store the converted TXT files.
        if os.path.abspath(current_dir) == txt_folder_abs:
            continue
        
        for file in files:
            if not file.endswith(".xml"):
                continue
            
            xml_path = os.path.join(current_dir, file)
            
            # Skip empty XML files.
            if os.path.getsize(xml_path) == 0:
                print(f"Skipping empty XML file: {xml_path}")
                continue
            
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
            except ET.ParseError:
                print(f"Skipping malformed XML file: {xml_path}")
                continue
            
            # Parse mandatory elements. If any are missing or invalid, skip the file.
            try:
                image_filename = root.find("filename").text
                width = int(root.find("size/width").text)
                height = int(root.find("size/height").text)
            except AttributeError:
                print(f"Missing required element(s) in XML file: {xml_path}")
                continue
            except ValueError:
                print(f"Invalid dimension values in XML file: {xml_path}")
                continue
            
            # Avoid division by zero.
            if width == 0 or height == 0:
                print(f"Skipping XML file with zero dimension: {xml_path}")
                continue
            
            # Use the XML file's original name (with .xml replaced with .txt).
            txt_file_name = os.path.splitext(file)[0] + ".txt"
            txt_file_path = os.path.join(txt_folder, txt_file_name)
            
            with open(txt_file_path, "w") as txt_file:
                for obj in root.findall("object"):
                    class_name_element = obj.find("name")
                    if class_name_element is None:
                        continue
                    class_name = class_name_element.text
                    if class_name not in CLASS_MAPPING:
                        continue  # Skip if class is not in mapping.
                    
                    class_id = CLASS_MAPPING[class_name]
                    bbox = obj.find("bndbox")
                    if bbox is None:
                        continue
                    try:
                        xmin = int(float(bbox.find("xmin").text))
                        ymin = int(float(bbox.find("ymin").text))
                        xmax = int(float(bbox.find("xmax").text))
                        ymax = int(float(bbox.find("ymax").text))
                    except (AttributeError, ValueError):
                        print(f"Skipping object with invalid bounding box in {xml_path}")
                        continue
                    
                    # Convert to YOLO format (normalized x_center, y_center, width, height)
                    x_center = (xmin + xmax) / 2.0 / width
                    y_center = (ymin + ymax) / 2.0 / height
                    bbox_width = (xmax - xmin) / width
                    bbox_height = (ymax - ymin) / height
                    
                    txt_file.write(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")
    
    print("Conversion completed successfully!")

# Example usage
xml_folder = "Labels-Only"
txt_folder = r"Labels-Only\Z-Combined_Labels"
convert_xml_to_yolo(xml_folder, txt_folder)
