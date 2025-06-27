import os
import zipfile
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

source_folder = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented"
output_zip = r"D:\Seminar Research - Sem 6th\YOLO-Quick-Setup\New_Split_Augmented.zip"
NUM_THREADS = os.cpu_count() or 4

# === Collect all files
file_paths = []
for root, _, files in os.walk(source_folder):
    for file in files:
        abs_path = os.path.join(root, file)
        rel_path = os.path.relpath(abs_path, os.path.dirname(source_folder))
        file_paths.append((abs_path, rel_path))

# === Function to read a file into memory
def read_file(abs_path, rel_path):
    try:
        with open(abs_path, 'rb') as f:
            data = f.read()
        return (rel_path, data)
    except Exception as e:
        return (rel_path, None)

# === Read in parallel
start = time.time()
results = []
with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
    futures = [executor.submit(read_file, abs, rel) for abs, rel in file_paths]
    for f in tqdm(as_completed(futures), total=len(futures), desc="Reading files", unit="file"):
        results.append(f.result())

# === Write to ZIP with progress bar
with zipfile.ZipFile(output_zip, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zipf:
    for rel_path, data in tqdm(results, desc="Writing to ZIP", unit="file"):
        if data is not None:
            zipf.writestr(rel_path, data)

end = time.time()
print(f"\n✅ ZIP archive created in {end - start:.2f} seconds")
print(f"Output: {output_zip}")
