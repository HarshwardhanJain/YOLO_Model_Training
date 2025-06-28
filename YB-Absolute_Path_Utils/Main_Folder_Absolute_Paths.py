import os
import pathspec

def list_files_with_gitignore(gitignore_path, folder_to_list):
    """
    List all files/folders under 'folder_to_list', ignoring files/folders as per 'gitignore_path'.
    """
    # Load ignore patterns from the provided gitignore file
    patterns = []
    if os.path.isfile(gitignore_path):
        with open(gitignore_path, "r", encoding="utf-8") as f:
            patterns = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    patterns.append(".git/")  # always ignore .git

    # The base for ignore patterns is the directory containing the .gitignore
    gitignore_base = os.path.dirname(gitignore_path)
    spec = pathspec.PathSpec.from_lines('gitwildmatch', patterns)

    all_paths = []

    for dirpath, dirnames, filenames in os.walk(folder_to_list):
        # Relpath from gitignore base, not from folder_to_list
        rel_dirpath = os.path.relpath(dirpath, gitignore_base).replace("\\", "/")
        rel_dirpath_dot = "." if rel_dirpath == "." else rel_dirpath

        # Remove ignored directories (don't descend into them)
        keep_dirs = []
        for d in dirnames:
            rel_dir = os.path.normpath(os.path.join(rel_dirpath, d)).replace("\\", "/")
            if not spec.match_file(rel_dir + "/"):
                keep_dirs.append(d)
        dirnames[:] = keep_dirs

        # Add the current directory itself if NOT ignored
        if not spec.match_file(rel_dirpath_dot + "/"):
            all_paths.append(os.path.abspath(dirpath))

        # Add files, but only if NOT ignored
        for fname in filenames:
            rel_file = os.path.normpath(os.path.join(rel_dirpath, fname)).replace("\\", "/")
            if not spec.match_file(rel_file):
                full_path = os.path.abspath(os.path.join(dirpath, fname))
                all_paths.append(full_path)

    return all_paths

# === Usage Example ===
if __name__ == "__main__":
    # Path to the .gitignore you want to use
    gitignore_path = r"D:\Seminar Research - Sem 6th\YOLO\.gitignore"
    # Any folder you want to scan (could be root or subfolder)
    folder_to_list = r"D:\Seminar Research - Sem 6th\YOLO"

    paths = list_files_with_gitignore(gitignore_path, folder_to_list)

    output_file = os.path.join(os.path.dirname(folder_to_list), r"D:\Seminar Research - Sem 6th\YOLO\YB-Absolute_Path_Utils\main_files_list.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        for path in paths:
            f.write(path + "\n")
    print(f"✅ File list saved to: {output_file} (Total: {len(paths)} items)")
