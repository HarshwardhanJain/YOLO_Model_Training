; NSIS Installer for YOLO Training UI

Outfile "YOLO_Trainer_Installer.exe"

InstallDir "$PROGRAMFILES\YOLOTrainer"

RequestExecutionLevel admin  ; Ensure admin privileges

ShowInstDetails show

; Check if already installed and show Uninstall option
InstallDirRegKey HKLM "Software\YOLOTrainer" "InstallPath"

Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Var PythonInstalledPath
Var PythonVersionCheck
Var VSCodeInstalled
Var CUDAInstalled

Section "Install YOLO Trainer"

    ; Ask the user for installation directory
    SetOutPath $INSTDIR

    ; Kill any running instances of GUI_Code.exe before proceeding
    nsExec::Exec 'taskkill /F /IM GUI_Code.exe /T'

    ; ==== Check if Python 3.11.4 is Installed ====
    ReadRegStr $PythonInstalledPath HKLM "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""
    StrCmp $PythonInstalledPath "" 0 CheckPythonVersion
    ReadRegStr $PythonInstalledPath HKCU "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""

CheckPythonVersion:
    StrCmp $PythonInstalledPath "" InstallPython  ; If not found, install it

    ExecWait '"$PythonInstalledPath\python.exe" -c "import sys; print(sys.version.split()[0])"' $PythonVersionCheck
    StrCmp $PythonVersionCheck "3.11.4" PythonFound

InstallPython:
    MessageBox MB_OK "Python 3.11.4 not found. Downloading and installing..."
    NSISdl::download "https://www.python.org/ftp/python/3.11.4/python-3.11.4-amd64.exe" "$INSTDIR\python_installer.exe"
    ExecWait "$INSTDIR\python_installer.exe /quiet InstallAllUsers=1 PrependPath=1"
    Delete "$INSTDIR\python_installer.exe"
    Goto PythonCheckComplete

PythonFound:
    MessageBox MB_OK "Python 3.11.4 is already installed."

PythonCheckComplete:

    ; ==== Check if VS Code is Installed ====
    ReadRegStr $VSCodeInstalled HKLM "SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\{C8C4C43E-4F2F-4F9F-823D-F774E0B1B34A}" "DisplayName"
    StrCmp $VSCodeInstalled "" InstallVSCode 0

    MessageBox MB_OK "VS Code is already installed."
    Goto VSCodeCheckComplete

InstallVSCode:
    MessageBox MB_OK "VS Code not found. Downloading and installing..."
    NSISdl::download "https://code.visualstudio.com/sha/download?build=stable&os=win32-x64-user" "$INSTDIR\VSCodeSetup.exe"
    ExecWait "$INSTDIR\VSCodeSetup.exe /silent /verysilent /norestart"
    Delete "$INSTDIR\VSCodeSetup.exe"

VSCodeCheckComplete:

    ; ==== Check if CUDA 11.8 is Installed ====
    ReadRegStr $CUDAInstalled HKLM "SOFTWARE\NVIDIA Corporation\Installer" "CUVersion"
    StrCmp $CUDAInstalled "11.8" CudaFound InstallCuda

InstallCuda:
    MessageBox MB_OK "CUDA 11.8 not found. Downloading and installing..."
    NSISdl::download "https://developer.download.nvidia.com/compute/cuda/11.8.0/network_installers/cuda_11.8.0_win10_network.exe" "$INSTDIR\cuda_installer.exe"
    ExecWait "$INSTDIR\cuda_installer.exe -s"
    Delete "$INSTDIR\cuda_installer.exe"
    Goto CudaCheckComplete

CudaFound:
    MessageBox MB_OK "CUDA 11.8 is already installed."

CudaCheckComplete:

    ; ==== Create Virtual Environment ====
    MessageBox MB_OK "Creating virtual environment..."
    ExecWait 'cmd /C python -m venv "$INSTDIR\venv"'

    ; ==== Install Dependencies ====
    MessageBox MB_OK "Installing dependencies..."
    ExecWait 'cmd /C "$INSTDIR\venv\Scripts\python.exe" -m pip install -r "requirements.txt"'

    ; ==== Copy Application Files ====
    File "D:\Seminar Research - Sem 6th\YOLOv8\ZB-YOLO_Trainer_Installer\GUI_Code.exe"
    File "requirements.txt"

    ; ==== Create a Desktop Shortcut ====
    CreateShortcut "$DESKTOP\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"

    ; ==== Register Application for Uninstallation ====
    WriteRegStr HKLM "Software\YOLOTrainer" "InstallPath" "$INSTDIR"
    WriteRegStr HKLM "Software\YOLOTrainer" "PythonInstalledPath" "$PythonInstalledPath"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "DisplayName" "YOLO Trainer"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "UninstallString" '"$INSTDIR\uninstall.exe"'
    WriteUninstaller "$INSTDIR\uninstall.exe"

    MessageBox MB_OK "Installation complete!"

SectionEnd

; ===== UNINSTALL SECTION =====
Section "Uninstall"

    ReadRegStr $INSTDIR HKLM "Software\YOLOTrainer" "InstallPath"
    ReadRegStr $PythonInstalledPath HKLM "Software\YOLOTrainer" "PythonInstalledPath"

    ; Remove application files
    MessageBox MB_OK "Removing YOLO Trainer files..."
    Delete "$INSTDIR\GUI_Code.exe"
    Delete "$INSTDIR\requirements.txt"
    RMDir /r "$INSTDIR\venv"
    RMDir "$INSTDIR"

    ; Remove desktop shortcut
    Delete "$DESKTOP\YOLOTrainer.lnk"

    ; If Python was installed by the installer, uninstall it
    StrCmp $PythonInstalledPath "" SkipPythonUninstall
    MessageBox MB_OKCANCEL "Do you want to uninstall Python 3.11.4?" IDOK UninstallPython
    Goto SkipPythonUninstall

UninstallPython:
    nsExec::Exec 'cmd /C rmdir /s /q "$PythonInstalledPath"'

SkipPythonUninstall:

    ; If CUDA was installed by the installer, uninstall it
    MessageBox MB_OKCANCEL "Do you want to uninstall CUDA 11.8?" IDOK UninstallCuda
    Goto SkipCudaUninstall

UninstallCuda:
    nsExec::Exec 'cmd /C rmdir /s /q "C:\Program Files\NVIDIA Corporation\CUDA 11.8"'

SkipCudaUninstall:

    ; If VS Code was installed by the installer, uninstall it
    MessageBox MB_OKCANCEL "Do you want to uninstall VS Code?" IDOK UninstallVSCode
    Goto SkipVSCodeUninstall

UninstallVSCode:
    ExecWait 'cmd /C "C:\Users\%USERNAME%\AppData\Local\Programs\Microsoft VS Code\unins000.exe /silent"'

SkipVSCodeUninstall:

    ; Remove registry keys
    DeleteRegKey HKLM "Software\YOLOTrainer"
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer"

    MessageBox MB_OK "Uninstallation complete!"

SectionEnd
