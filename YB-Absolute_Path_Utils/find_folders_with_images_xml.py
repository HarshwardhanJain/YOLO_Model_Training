import os

# Define image and xml extensions to look for
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
XML_EXTENSION = '.xml'

def find_folders_with_files(root_folder):
    """
    Recursively traverse the folder structure.
    Stop recursing further into a folder if an image or xml file is found inside.
    Returns a list of folder paths that contain image or xml files.
    """
    matched_folders = []

    def recurse(folder):
        entries = os.listdir(folder)
        # Check if folder contains any image or xml files
        for entry in entries:
            entry_path = os.path.join(folder, entry)
            if os.path.isfile(entry_path):
                ext = os.path.splitext(entry)[1].lower()
                if ext in IMAGE_EXTENSIONS or ext == XML_EXTENSION:
                    matched_folders.append(folder)
                    return  # Stop recursion deeper here

        # If no files found here, recurse into subfolders
        for entry in entries:
            entry_path = os.path.join(folder, entry)
            if os.path.isdir(entry_path):
                recurse(entry_path)

    recurse(root_folder)
    return matched_folders

def main():
    root_folder = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\21431547"

    folders = find_folders_with_files(root_folder)
    print("Folders containing images or XML files:")
    for f in folders:
        print(f)

    # Optional: save to text file
    with open("folders_with_images_or_xml.txt", "w") as f:
        for folder in folders:
            f.write(folder + "\n")

if __name__ == "__main__":
    main()
