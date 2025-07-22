import os
import pathspec

def list_files_with_gitignore(gitignore_path, folder_to_list):
    patterns = []
    if os.path.isfile(gitignore_path):
        with open(gitignore_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    patterns.append(s)
    patterns.append('.git/')  # always ignore .git

    gitignore_base = os.path.abspath(os.path.dirname(gitignore_path))
    spec = pathspec.PathSpec.from_lines('gitwildmatch', patterns)
    all_paths = []

    for dirpath, dirnames, filenames in os.walk(folder_to_list, topdown=True):
        rel_dirpath = os.path.relpath(dirpath, gitignore_base).replace("\\", "/")
        if rel_dirpath == '.':
            rel_dirpath = ''

        new_dirnames = []
        for d in dirnames:
            rel_dir = os.path.normpath(os.path.join(rel_dirpath, d)).replace("\\", "/")
            if not spec.match_file(rel_dir + '/'):
                new_dirnames.append(d)
        dirnames[:] = new_dirnames

        full_dir_path = os.path.abspath(dirpath)
        rel_dir_path_slash = (rel_dirpath + '/') if rel_dirpath else ''
        if not spec.match_file(rel_dir_path_slash):
            all_paths.append(full_dir_path)

        for fname in filenames:
            rel_file = os.path.normpath(os.path.join(rel_dirpath, fname)).replace("\\", "/")
            if not spec.match_file(rel_file):
                all_paths.append(os.path.abspath(os.path.join(dirpath, fname)))
    return all_paths

if __name__ == "__main__":
    gitignore_path = r"D:\Seminar Research - Sem 6th\YOLO_Model_Training\.gitignore"
    folder_to_list = r"D:\Seminar Research - Sem 6th\YOLO_Model_Training"

    paths = list_files_with_gitignore(gitignore_path, folder_to_list)

    output_file = os.path.join(
        folder_to_list, "YB-Absolute_Path_Utils", r"D:\Seminar Research - Sem 6th\YOLO_Model_Training\YB-Absolute_Path_Utils\main_files_list.txt"
    )
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for path in paths:
            f.write(path + "\n")
    print(f"✅ File list saved to: {output_file} (Total: {len(paths)} items)")
