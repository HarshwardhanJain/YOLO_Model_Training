@echo off
echo Building YOLO GUI...

pyinstaller --onefile --noconsole --clean ^
--icon="ZA-GUI-Script\icon.ico" ^
--hidden-import=jaraco.text ^
--hidden-import=jaraco.functools ^
--hidden-import=ultralytics ^
--hidden-import=torch._C ^
--hidden-import=multiprocessing.spawn ^
--hidden-import=PyQt6.sip ^
--hidden-import=appdirs ^
--collect-submodules=torch ^
--collect-submodules=ultralytics ^
--collect-submodules=jaraco.text ^
--collect-submodules=jaraco.functools ^
--collect-submodules=appdirs ^
--collect-all=PyQt6 ^
--copy-metadata=torch ^
--copy-metadata=ultralytics ^
--copy-metadata=PyYAML ^
--copy-metadata=jaraco.text ^
--copy-metadata=jaraco.functools ^
--copy-metadata=appdirs ^
--copy-metadata=setuptools ^
--copy-metadata=wheel ^
--copy-metadata=PyQt6 ^
"ZA-GUI-Script\GUI_Code.py"

echo Build complete!
pause
