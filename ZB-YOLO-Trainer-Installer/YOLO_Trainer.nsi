; NSIS Installer for YOLO Training UI

Outfile "YOLO_Trainer_Installer.exe"
Icon "yolo_icon.ico"
UninstallIcon "yolo_icon.ico"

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

    ; Prepare install log
    FileOpen $9 "$INSTDIR\install_log.txt" w
    FileWrite $9 "==== YOLO Trainer Installation Log ====$\r$\n"

    ; Kill any running instances
    nsExec::ExecToStack 'taskkill /F /IM GUI_Code.exe /T'

    ; === STEP 1: Try Registry (HKLM first, then HKCU)
    ReadRegStr $PythonInstalledPath HKLM "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""
    StrCmp $PythonInstalledPath "" 0 +2
    ReadRegStr $PythonInstalledPath HKCU "SOFTWARE\Python\PythonCore\3.11\InstallPath" ""

    ; === STEP 2: Verify Python found
    StrCmp $PythonInstalledPath "" CheckWherePython  
    IfFileExists "$PythonInstalledPath\python.exe" 0 CheckWherePython

    nsExec::ExecToStack '"$PythonInstalledPath\python.exe" -c "import sys; print(sys.version.split()[0])"'
    Pop $0
    Pop $PythonVersionOutput
    StrCpy $R0 $PythonVersionOutput 6
    StrCmp $R0 "3.11.4" PythonFound CheckWherePython

    CheckWherePython:
    nsExec::ExecToStack 'cmd /C where python'
    Pop $0
    Pop $PythonInstalledPath
    IfFileExists "$PythonInstalledPath" 0 InstallPython

    nsExec::ExecToStack '"$PythonInstalledPath" -c "import sys; print(sys.version.split()[0])"'
    Pop $0
    Pop $PythonVersionOutput
    StrCpy $R0 $PythonVersionOutput 6
    StrCmp $R0 "3.11.4" PythonFound InstallPython

    ; === Python not found
    InstallPython:
    MessageBox MB_YESNO "Python 3.11.4 not found. Install now?" IDYES DoInstallPython
    Goto SkipInstallPython

    DoInstallPython:
        FileWrite $9 "Installing bundled Python 3.11.4...$\r$\n"
        File "python-3.11.4-amd64.exe"
        ExecWait '"$INSTDIR\python-3.11.4-amd64.exe" /quiet InstallAllUsers=1 PrependPath=1'
        Delete "$INSTDIR\python-3.11.4-amd64.exe"
        StrCpy $PythonInstalledByInstaller 1
        Goto PythonCheckComplete

    SkipInstallPython:
        FileWrite $9 "User skipped Python 3.11.4 installation. (Warning)$\r$\n"

    PythonFound:
        FileWrite $9 "Python 3.11.4 already installed.$\r$\n"

    PythonCheckComplete:

    ; === Check for VS Code ===
    nsExec::ExecToStack 'cmd /C code --version'
    Pop $0
    StrCmp $0 "0" VSCodeFound InstallVSCode

    InstallVSCode:
    MessageBox MB_YESNO "VS Code not found. Install now?" IDYES DoInstallVSCode
    Goto SkipInstallVSCode

    DoInstallVSCode:
        FileWrite $9 "Installing VS Code...$\r$\n"
        ExecWait 'powershell -Command "& {Invoke-WebRequest -Uri https://code.visualstudio.com/sha/download?build=stable&os=win32-x64-user -OutFile $INSTDIR\VSCodeSetup.exe}"'
        ExecWait 'powershell -Command "& {Start-Process -FilePath $INSTDIR\VSCodeSetup.exe -ArgumentList \"/silent /verysilent /norestart\" -Wait}"'
        Delete "$INSTDIR\VSCodeSetup.exe"
        Goto VSCodeCheckComplete

    SkipInstallVSCode:
        FileWrite $9 "User skipped VS Code installation.$\r$\n"

    VSCodeFound:
        FileWrite $9 "VS Code already installed.$\r$\n"

    VSCodeCheckComplete:

    ; === Check for CUDA ===
    ReadEnvStr $CUDAInstalled "CUDA_PATH_V11_8"
    StrCmp $CUDAInstalled "" InstallCuda CudaFound

    InstallCuda:
    MessageBox MB_YESNO "CUDA 11.8 not found. Install now?" IDYES DoInstallCuda
    Goto SkipInstallCuda

    DoInstallCuda:
        FileWrite $9 "Installing CUDA 11.8...$\r$\n"
        ExecWait 'powershell -Command "& {Invoke-WebRequest -Uri https://developer.download.nvidia.com/compute/cuda/11.8.0/network_installers/cuda_11.8.0_win10_network.exe -OutFile $INSTDIR\cuda_installer.exe}"'
        ExecWait 'powershell -Command "& {Start-Process -FilePath $INSTDIR\cuda_installer.exe -ArgumentList \"-s\" -Wait}"'
        Delete "$INSTDIR\cuda_installer.exe"
        StrCpy $CUDAInstalledByInstaller 1
        Goto CudaCheckComplete

    SkipInstallCuda:
        FileWrite $9 "User skipped CUDA 11.8 installation. Will use CPU.$\r$\n"

    CudaFound:
        FileWrite $9 "CUDA 11.8 already installed.$\r$\n"

    CudaCheckComplete:

    ; === Extract Application Files ===
    FileWrite $9 "Copying application files...$\r$\n"
    File "GUI_Code.exe"
    File "requirements.txt"
    File "yolo11n.pt"

    ; === Create Virtual Environment ===
    FileWrite $9 "Creating virtual environment...$\r$\n"
    ExecWait '"$PythonInstalledPath\python.exe" -m venv "$INSTDIR\venv"'

    ; Update environment
    WriteRegStr HKLM "SYSTEM\CurrentControlSet\Control\Session Manager\Environment" "YOLOTrainerVENV" "$INSTDIR\venv\Scripts"

    ; === Install Dependencies ===
    FileWrite $9 "Installing dependencies (pip)...$\r$\n"
    ExecWait 'cmd /C ""$INSTDIR\venv\Scripts\python.exe" -m pip install -r "$INSTDIR\requirements.txt" > "$INSTDIR\pip_install.log" 2>&1"'

    ; === Shortcuts ===
    CreateShortcut "$DESKTOP\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"
    CreateDirectory "$SMPROGRAMS\YOLOTrainer"
    CreateShortcut "$SMPROGRAMS\YOLOTrainer\YOLOTrainer.lnk" "$INSTDIR\GUI_Code.exe"

    ; === Register Uninstaller ===
    WriteRegStr HKLM "Software\YOLOTrainer" "InstallPath" "$INSTDIR"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "DisplayName" "YOLO Trainer"
    WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer" "UninstallString" '"$INSTDIR\uninstall.exe"'
    WriteUninstaller "$INSTDIR\uninstall.exe"

    ; === Finalize Log ===
    FileWrite $9 "Installation completed successfully.$\r$\n"
    FileClose $9

    MessageBox MB_OK "Installation complete! Please review install_log.txt for detailed info."

SectionEnd

Section "Uninstall"

    ReadRegStr $INSTDIR HKLM "Software\YOLOTrainer" "InstallPath"

    MessageBox MB_OK "Removing YOLO Trainer..."

    Delete "$INSTDIR\GUI_Code.exe"
    Delete "$INSTDIR\requirements.txt"
    Delete "$INSTDIR\yolo11n.pt"
    Delete "$INSTDIR\install_log.txt"
    Delete "$INSTDIR\pip_install.log"
    RMDir /r "$INSTDIR\venv"
    RMDir "$INSTDIR"

    Delete "$DESKTOP\YOLOTrainer.lnk"
    Delete "$SMPROGRAMS\YOLOTrainer\YOLOTrainer.lnk"
    RMDir "$SMPROGRAMS\YOLOTrainer"

    ; Ask about Python uninstall
    StrCmp $PythonInstalledByInstaller 1 0 SkipPythonUninstall
    MessageBox MB_OKCANCEL "Uninstall Python 3.11.4 installed by this installer?" IDOK UninstallPython
    Goto SkipPythonUninstall

    UninstallPython:
    MessageBox MB_ICONEXCLAMATION "Please manually uninstall Python from Control Panel."

    SkipPythonUninstall:

    ; Ask about CUDA uninstall
    StrCmp $CUDAInstalledByInstaller 1 0 SkipCudaUninstall
    MessageBox MB_OKCANCEL "Uninstall CUDA 11.8 installed by this installer?" IDOK UninstallCuda
    Goto SkipCudaUninstall

    UninstallCuda:
    MessageBox MB_ICONEXCLAMATION "Please manually uninstall CUDA 11.8 from Control Panel."

    SkipCudaUninstall:

    DeleteRegKey HKLM "Software\YOLOTrainer"
    DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\YOLOTrainer"

    MessageBox MB_OK "YOLO Trainer Uninstalled."

SectionEnd
