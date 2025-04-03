; NSIS Installer for YOLO Training UI
Outfile "YOLO_Trainer_Installer.exe"

InstallDir "$PROGRAMFILES\YOLOTrainer"
RequestExecutionLevel admin  ; Ensure admin privileges
; SilentInstall silent         ; Enable silent installation
ShowInstDetails show

; Check if already installed and show Uninstall option
InstallDirRegKey HKLM "Software\YOLOTrainer" "InstallPath"

Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Var PythonInstalledPath
Var PythonVersionCheck
Var CUDAInstalled
Var PythonInstalledByInstaller
Var CUDAInstalledByInstaller

Section "Install YOLO Trainer"

    ; Set installation directory
    SetOutPath $INSTDIR

    ; Kill any running instances of GUI_Code.exe
    nsExec::Exec 'taskkill /F /IM GUI_Code.exe /T'

    ; ==== Check if Python 3.11.4 is Installed ====
    ReadRegStr $PythonInstalledPath HKLM "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""
    StrCmp $PythonInstalledPath "" 0 CheckPythonVersion
    ReadRegStr $PythonInstalledPath HKCU "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""

CheckPythonVersion:
    StrCmp $PythonInstalledPath "" InstallPython  ; If not found, install it

    ; Properly check Python version
    nsExec::ExecToStack '"$PythonInstalledPath\python.exe" -c "import sys; print(sys.version)"'
    Pop $PythonVersionCheck  ; Pop the return code (not needed here)
    Pop $PythonVersionCheck  ; Pop the output (e.g., "3.11.4 (tags/v3.11.4:d2340ef, ...)")

    ; Extract the first part of the version string (e.g., "3.11.4")
    StrCpy $PythonVersionCheck $PythonVersionCheck 5  ; Extract the first 5 characters (e.g., "3.11.")

    ; Compare the extracted version
    StrCmp $PythonVersionCheck "3.11." PythonFound InstallPython  ; If version is not 3.11.x, install it

InstallPython:
    MessageBox MB_OK "Python 3.11.4 not found. Downloading and installing..."
    ExecWait 'powershell -Command "& {Invoke-WebRequest -Uri https://www.python.org/ftp/python/3.11.4/python-3.11.4-amd64.exe -OutFile $INSTDIR\python_installer.exe}"'
    ExecWait 'powershell -Command "& {Start-Process -FilePath $INSTDIR\python_installer.exe -ArgumentList \"/quiet InstallAllUsers=1 PrependPath=1\" -Wait}"'
    Delete "$INSTDIR\python_installer.exe"
    StrCpy $PythonInstalledByInstaller 1
    Goto PythonCheckComplete

PythonFound:
    MessageBox MB_OK "Python 3.11.4 is already installed."

PythonCheckComplete:

    ; ==== Check if VS Code is Installed ====
    ; Run the command to check for VS Code version
    nsExec::ExecToStack 'cmd /C code --version'
    Pop $0  ; Pop the return code
    StrCmp $0 "0" VSCodeFound InstallVSCode  ; If return code is 0, VS Code is found

InstallVSCode:
    MessageBox MB_OK "VS Code not found. Downloading and installing..."
    ExecWait 'powershell -Command "& {Invoke-WebRequest -Uri https://code.visualstudio.com/sha/download?build=stable&os=win32-x64-user -OutFile $INSTDIR\VSCodeSetup.exe}"'
    ExecWait 'powershell -Command "& {Start-Process -FilePath $INSTDIR\VSCodeSetup.exe -ArgumentList \"/silent /verysilent /norestart\" -Wait}"'
    Delete "$INSTDIR\VSCodeSetup.exe"
    Goto VSCodeCheckComplete

VSCodeFound:
    MessageBox MB_OK "VS Code is already installed."

VSCodeCheckComplete:

    ; ==== Check if CUDA 11.8 is Installed ====
    nsExec::ExecToStack '"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe" --query-gpu=name --format=csv'
    Pop $CUDAInstalled
    StrCmp $CUDAInstalled "" InstallCuda CudaFound

InstallCuda:
    MessageBox MB_OK "CUDA 11.8 not found. Downloading and installing..."
    ExecWait 'powershell -Command "& {Invoke-WebRequest -Uri https://developer.download.nvidia.com/compute/cuda/11.8.0/network_installers/cuda_11.8.0_win10_network.exe -OutFile $INSTDIR\cuda_installer.exe}"'
    ExecWait 'powershell -Command "& {Start-Process -FilePath $INSTDIR\cuda_installer.exe -ArgumentList \"-s\" -Wait}"'
    Delete "$INSTDIR\cuda_installer.exe"
    StrCpy $CUDAInstalledByInstaller 1
    Goto CudaCheckComplete

CudaFound:
    MessageBox MB_OK "CUDA 11.8 is already installed."

CudaCheckComplete:

    ; ==== Create Virtual Environment ====
    MessageBox MB_OK "Creating virtual environment..."
    ExecWait 'cmd /C python -m venv "$INSTDIR\venv"'

    ; Add venv path to environment variables
    WriteRegStr HKLM "SYSTEM\CurrentControlSet\Control\Session Manager\Environment" "YOLOTrainerVENV" "$INSTDIR\venv\Scripts"

    ; ==== Install Dependencies ====
    MessageBox MB_OK "Installing dependencies..."
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip install -r "$INSTDIR\requirements.txt" || pip install ultralytics torch numpy opencv-python"'

    ; ==== Copy Application Files ====
    File "D:\Seminar Research - Sem 6th\YOLOv8\ZB-YOLO_Trainer_Installer\GUI_Code.exe"
    File "requirements.txt"

    ; ==== Create Shortcuts ====
    CreateShortcut "$DESKTOP\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"
    CreateShortcut "$SMPROGRAMS\YOLOTrainer\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"

    ; ==== Register Application for Uninstallation ====
    WriteRegStr HKLM "Software\YOLOTrainer" "InstallPath" "$INSTDIR"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "DisplayName" "YOLO Trainer"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "UninstallString" '"$INSTDIR\uninstall.exe"'
    WriteUninstaller "$INSTDIR\uninstall.exe"

    ; ==== Log Installation ====
    FileOpen $0 "$INSTDIR\install_log.txt" w
    FileWrite $0 "Installation completed successfully."
    FileClose $0

    MessageBox MB_OK "Installation complete!"

SectionEnd

; ===== UNINSTALL SECTION =====
Section "Uninstall"

    ReadRegStr $INSTDIR HKLM "Software\YOLOTrainer" "InstallPath"

    ; Remove application files
    MessageBox MB_OK "Removing YOLO Trainer files..."
    Delete "$INSTDIR\GUI_Code.exe"
    Delete "$INSTDIR\requirements.txt"
    RMDir /r "$INSTDIR\venv"
    RMDir "$INSTDIR"

    ; Remove shortcuts
    Delete "$DESKTOP\YOLOTrainer.lnk"
    Delete "$SMPROGRAMS\YOLOTrainer\YOLOTrainer.lnk"

    ; If Python was installed by the installer, uninstall it
    StrCmp $PythonInstalledByInstaller 1 0 SkipPythonUninstall
    MessageBox MB_OKCANCEL "Do you want to uninstall Python 3.11.4?" IDOK UninstallPython
    Goto SkipPythonUninstall

UninstallPython:
    nsExec::Exec 'cmd /C rmdir /s /q "$PythonInstalledPath"'

SkipPythonUninstall:

    ; If CUDA was installed by the installer, uninstall it
    StrCmp $CUDAInstalledByInstaller 1 0 SkipCudaUninstall
    MessageBox MB_OKCANCEL "Do you want to uninstall CUDA 11.8?" IDOK UninstallCuda
    Goto SkipCudaUninstall

UninstallCuda:
    nsExec::Exec 'cmd /C rmdir /s /q "C:\Program Files\NVIDIA Corporation\CUDA 11.8"'

SkipCudaUninstall:

    ; Remove registry keys
    DeleteRegKey HKLM "Software\YOLOTrainer"
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer"

    MessageBox MB_OK "Uninstallation complete!"

SectionEnd
