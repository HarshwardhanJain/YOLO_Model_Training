# utils/process_utils.py

import os
import sys
import logging
import traceback
import psutil

def kill_process_tree(pid):
    try:
        parent = psutil.Process(pid)
        descendants = parent.children(recursive=True) + [parent]
        for proc in descendants:
            try:
                proc.kill()
            except Exception as e:
                logging.warning(f"Could not kill PID {proc.pid}: {e}")
    except Exception as e:
        logging.warning(f"Failed to kill process tree for PID {pid}: {e}")

def resource_path(relative_path):
    if getattr(sys, 'frozen', False):
        base_path = os.path.dirname(sys.executable)
    else:
        base_path = os.path.dirname(os.path.abspath(sys.argv[0]))
    return os.path.join(base_path, relative_path)

def safe_slot(fn):
    from PyQt6.QtWidgets import QMessageBox
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            logging.error("Exception in %s:\n%s", fn.__name__, traceback.format_exc())
            QMessageBox.critical(None, "Error",
                                 f"An unexpected error occurred in {fn.__name__}.\n"
                                 "Check logs for details.")
    return wrapper
