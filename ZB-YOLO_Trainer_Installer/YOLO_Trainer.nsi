; NSIS Installer for YOLO Training UI

Outfile "YOLO_Trainer_Installer.exe"
InstallDir "$PROGRAMFILES\YOLOTrainer"
RequestExecutionLevel admin  ; Ensure admin privileges

Section "Install YOLO Trainer"
    SetOutPath "$INSTDIR"

    ; Kill any running instances of GUI_Code.exe before proceeding
    nsExec::Exec 'taskkill /F /IM GUI_Code.exe /T'

    ; Check if Python 3.11.4 is installed
    ReadRegStr $0 HKLM "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""
    StrCmp $0 "" 0 SkipPythonDownload

    MessageBox MB_OK "Python 3.11.4 not found. Downloading and installing..."
    NSISdl::download "https://www.python.org/ftp/python/3.11.4/python-3.11.4-amd64.exe" "$INSTDIR\python_installer.exe"
    ExecWait "$INSTDIR\python_installer.exe /quiet InstallAllUsers=1 PrependPath=1"
    Delete "$INSTDIR\python_installer.exe"

    SkipPythonDownload:

    ; Create a virtual environment
    ExecWait 'cmd /C python -m venv "$INSTDIR\venv"'

    ; Check and install dependencies
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip show PyQt6' $0
    StrCmp $0 "" +2
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip install PyQt6'

    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip show ultralytics' $0
    StrCmp $0 "" +2
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip install ultralytics'

    ; Install CUDA-compatible dependencies
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118'

    ; Copy application files
    File "D:\Seminar Research - Sem 6th\YOLOv8\ZB-YOLO_Trainer_Installer\GUI_Code.exe"  ; This will now work without errors
    File "requirements.txt"
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip install -r "$INSTDIR\requirements.txt"'

    ; Create a desktop shortcut
    CreateShortcut "$DESKTOP\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"

SectionEnd

Section "Uninstall"
    Delete "$INSTDIR\GUI_Code.exe"
    Delete "$INSTDIR\requirements.txt"
    RMDir /r "$INSTDIR\venv"
    RMDir "$INSTDIR"
    Delete "$DESKTOP\YOLOTrainer.lnk"
SectionEnd
