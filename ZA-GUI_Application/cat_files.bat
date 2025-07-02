@echo off
setlocal enabledelayedexpansion

REM List of files
set files[0]=E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLOv8\ZA-GUI_Application\main.py
set files[1]=E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLOv8\ZA-GUI_Application\datasets\in_memory_dataset.py
set files[2]=E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLOv8\ZA-GUI_Application\trainer\training_worker.py
set files[3]=E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLOv8\ZA-GUI_Application\utils\logging_utils.py
set files[4]=E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLOv8\ZA-GUI_Application\utils\process_utils.py
set files[5]=E:\YOLO-Quick-Setup\New-April-21-25-Installer\YOLOv8\ZA-GUI_Application\widgets\ClassesWidget.py

set count=0

:show_next
set file=!files[%count%]!
if "%file%"=="" goto end
echo Showing: !file!
bash -c "cat '!file!'"
REM Copy content to clipboard
bash -c "cat '!file!'" | clip
echo (File content copied to clipboard.)
set /p DUMMY=Press Enter to continue...
set /a count+=1
goto show_next

:end
echo All files displayed.
pause
