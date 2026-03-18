# video_utils.py

def set_always_on_top(window_name):
    try:
        import win32gui
        import win32con
        hwnd = win32gui.FindWindow(None, window_name)
        if hwnd:
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0,0,0,0,
                                  win32con.SWP_NOMOVE | win32con.SWP_NOSIZE)
    except Exception:
        pass

def get_geotag():
    # If you have a way to get GPS, implement here.
    # Placeholder: return "N/A", "N/A"
    return "N/A", "N/A"
