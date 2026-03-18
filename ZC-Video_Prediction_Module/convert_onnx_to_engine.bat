@echo off
set TRTEXEC=C:\TensorRT-8.6.1.6\bin\trtexec.exe
set ONNX=E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model\best.onnx
set ENGINE=E:\YOLO-Quick-Setup\New-April-21-25-Installer\latest_train_model\best.engine

REM ---- Convert ONNX to TensorRT Engine (with FP16 for speed) ----
"%TRTEXEC%" --onnx=%ONNX% --saveEngine=%ENGINE% --fp16 --shapes=images:1x3x640x640

pause
