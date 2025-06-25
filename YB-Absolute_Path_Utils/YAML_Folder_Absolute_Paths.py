import os

def load_gitignore(root_dir):
    ignore_paths = set()
    gitignore_path = os.path.join(root_dir, ".gitignore")
    if os.path.isfile(gitignore_path):
        with open(gitignore_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                rel_path = line.rstrip("/\\")
                abs_path = os.path.abspath(os.path.join(root_dir, rel_path))
                ignore_paths.add(abs_path)
    return ignore_paths

def is_inside_ignored(path, ignored):
    return any(path == ig or path.startswith(ig + os.sep) for ig in ignored)

def list_all_files_respecting_gitignore(root_dir, save_to_file=False, output_file=r"YB-Find-Absolute-Paths\yaml_files_list.txt"):
    all_paths = []
    ignored = load_gitignore(root_dir)

    print("🛑 Ignored paths:")
    for ig in ignored:
        print(" -", ig)

    for dirpath, dirnames, filenames in os.walk(root_dir):
        abs_dirpath = os.path.abspath(dirpath)

        # Skip hidden dirs
        if os.path.basename(abs_dirpath).startswith('.'):
            dirnames[:] = []  # Don't descend
            continue

        if abs_dirpath in ignored:
            all_paths.append(abs_dirpath)
            dirnames[:] = []  # Don't go deeper
            continue

        if is_inside_ignored(abs_dirpath, ignored):
            continue

        all_paths.append(abs_dirpath)

        dirnames[:] = [d for d in dirnames if not d.startswith('.') and not is_inside_ignored(os.path.join(dirpath, d), ignored)]

        for fname in filenames:
            if fname.startswith('.'):
                continue
            full_path = os.path.abspath(os.path.join(dirpath, fname))
            if not is_inside_ignored(full_path, ignored):
                all_paths.append(full_path)
                print("✔ Found:", full_path)

    if save_to_file:
        with open(output_file, "w", encoding="utf-8") as f:
            for path in all_paths:
                f.write(path + "\n")
        print(f"✅ File list saved to: {output_file} (Total: {len(all_paths)} items)")
    else:
        print("✅ Total items found:", len(all_paths))

    return all_paths

# === Usage ===
project_folder = r"C:\Users\Jain\AppData\Local\Programs\Python\Python311\Lib\site-packages\ultralytics\cfg\models"
paths = list_all_files_respecting_gitignore(project_folder, save_to_file=True)
