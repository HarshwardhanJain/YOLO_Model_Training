; NSIS Installer for YOLO Training UI

Outfile "YOLO_Trainer_Installer.exe"

InstallDir "$PROGRAMFILES\YOLOTrainer"

RequestExecutionLevel admin

ShowInstDetails show

InstallDirRegKey HKLM "Software\YOLOTrainer" "InstallPath"

Page directory
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Var PythonInstalledPath
Var PythonVersionOutput
Var CUDAInstalled
Var PythonInstalledByInstaller
Var CUDAInstalledByInstaller

SetCompress auto
SetCompressor lzma

Section "Install YOLO Trainer"

    SetOutPath $INSTDIR

    ; Kill any running instances
    nsExec::ExecToStack 'taskkill /F /IM GUI_Code.exe /T'

    ; === STEP 1: Try Registry (HKLM first, then HKCU)
    ReadRegStr $PythonInstalledPath HKLM "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""
    StrCmp $PythonInstalledPath "" 0 +2
    ReadRegStr $PythonInstalledPath HKCU "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""

    ; === STEP 2: If found in registry, verify it's correct
    StrCmp $PythonInstalledPath "" CheckWherePython  ; If still empty, fallback to where
    IfFileExists "$PythonInstalledPath\python.exe" 0 CheckWherePython

    DetailPrint "Found Python in registry: $PythonInstalledPath"
    nsExec::ExecToStack '"$PythonInstalledPath\python.exe" -c "import sys; print(sys.version.split()[0])"'
    Pop $0
    Pop $PythonVersionOutput
    DetailPrint "Detected Python version: $PythonVersionOutput"
    ; Trim version output to first 6 characters to avoid trailing whitespace/newline issues
    StrCpy $R0 $PythonVersionOutput 6
    DetailPrint "Trimmed Python version: $R0"
    StrCmp $R0 "3.11.4" PythonFound CheckWherePython

    CheckWherePython:
    ; === STEP 3: Fallback to "where python"
    nsExec::ExecToStack 'cmd /C where python'
    Pop $0
    Pop $PythonInstalledPath
    IfFileExists "$PythonInstalledPath" 0 InstallPython

    DetailPrint "Found Python using 'where': $PythonInstalledPath"
    nsExec::ExecToStack '"$PythonInstalledPath" -c "import sys; print(sys.version.split()[0])"'
    Pop $0
    Pop $PythonVersionOutput
    DetailPrint "Detected Python version from where: $PythonVersionOutput"
    StrCpy $R0 $PythonVersionOutput 6
    DetailPrint "Trimmed Python version: $R0"
    StrCmp $R0 "3.11.4" PythonFound InstallPython

    ; === STEP 4: Python Not Found or Wrong Version
    InstallPython:
    MessageBox MB_OK "Python 3.11.4 not found. Installing bundled setup..."
    File "python-3.11.4-amd64.exe"
    ExecWait '"$INSTDIR\python-3.11.4-amd64.exe" /quiet InstallAllUsers=1 PrependPath=1'
    Delete "$INSTDIR\python-3.11.4-amd64.exe"
    StrCpy $PythonInstalledByInstaller 1
    Goto PythonCheckComplete

    PythonFound:
    MessageBox MB_OK "Python 3.11.4 is already installed and valid."

    PythonCheckComplete:

    ; ==== Check if VS Code is Installed ====
    nsExec::ExecToStack 'cmd /C code --version'
    Pop $0
    StrCmp $0 "0" VSCodeFound InstallVSCode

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
    ReadEnvStr $CUDAInstalled "CUDA_PATH_V11_8"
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

    ; ==== Copy Files ====
    MessageBox MB_OK "Extracting application files..."
    File "D:\Seminar Research - Sem 6th\YOLOv8\ZB-YOLO_Trainer_Installer\GUI_Code.exe"
    File "requirements.txt"

    ; ==== Create Virtual Environment ====
    MessageBox MB_OK "Creating virtual environment..."
    ExecWait '"$PythonInstalledPath\python.exe" -m venv "$INSTDIR\venv"'

    ; Add to env and refresh
    WriteRegStr HKLM "SYSTEM\CurrentControlSet\Control\Session Manager\Environment" "YOLOTrainerVENV" "$INSTDIR\venv\Scripts"
    ExecWait 'powershell -Command "[Environment]::SetEnvironmentVariable(\"YOLOTrainerVENV\", \"$INSTDIR\\venv\\Scripts\", [System.EnvironmentVariableTarget]::Machine)"'
    ExecWait 'powershell -Command "& {[System.Runtime.InteropServices.Marshal]::PtrToStringAuto([System.Runtime.InteropServices.Marshal]::StringToHGlobalAuto(\"Environment\")); [Environment]::Exit(0)}"'

    ; ==== Install Dependencies ====
    MessageBox MB_OK "Installing dependencies..."
    ExecWait 'cmd /C ""$INSTDIR\venv\Scripts\python.exe" -m pip install -r "$INSTDIR\requirements.txt" > "$INSTDIR\pip_install.log" 2>&1"'
    MessageBox MB_OK "Dependency installation complete. Please check pip_install.log in the installation folder for details."

    ; ==== Create Shortcuts ====
    CreateShortcut "$DESKTOP\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"
    CreateDirectory "$SMPROGRAMS\YOLOTrainer"
    CreateShortcut "$SMPROGRAMS\YOLOTrainer\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"

    ; ==== Register Uninstaller ====
    WriteRegStr HKLM "Software\YOLOTrainer" "InstallPath" "$INSTDIR"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "DisplayName" "YOLO Trainer"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "UninstallString" '"$INSTDIR\uninstall.exe"'
    WriteUninstaller "$INSTDIR\uninstall.exe"

    ; ==== Log Install ====
    FileOpen $0 "$INSTDIR\install_log.txt" w
    FileWrite $0 "Installation completed successfully."
    FileClose $0

    MessageBox MB_OK "Installation complete!"

SectionEnd

Section "Uninstall"

    ReadRegStr $INSTDIR HKLM "Software\YOLOTrainer" "InstallPath"

    MessageBox MB_OK "Removing YOLO Trainer files..."

    Delete "$INSTDIR\GUI_Code.exe"
    Delete "$INSTDIR\requirements.txt"
    RMDir /r "$INSTDIR\venv"
    RMDir "$INSTDIR"

    Delete "$DESKTOP\YOLOTrainer.lnk"
    Delete "$SMPROGRAMS\YOLOTrainer\YOLOTrainer.lnk"
    RMDir "$SMPROGRAMS\YOLOTrainer"

    StrCmp $PythonInstalledByInstaller 1 0 SkipPythonUninstall
    MessageBox MB_OKCANCEL "Do you want to uninstall Python 3.11.4?" IDOK UninstallPython
    Goto SkipPythonUninstall

    UninstallPython:
    MessageBox MB_ICONEXCLAMATION "Python was installed globally. Manual uninstall is safer."

    SkipPythonUninstall:

    StrCmp $CUDAInstalledByInstaller 1 0 SkipCudaUninstall
    MessageBox MB_OKCANCEL "Do you want to uninstall CUDA 11.8?" IDOK UninstallCuda
    Goto SkipCudaUninstall

    UninstallCuda:
    MessageBox MB_ICONEXCLAMATION "Please uninstall CUDA 11.8 manually using the NVIDIA control panel or Programs & Features."

    SkipCudaUninstall:

    DeleteRegKey HKLM "Software\YOLOTrainer"
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer"

    MessageBox MB_OK "Uninstallation complete!"

SectionEnd
