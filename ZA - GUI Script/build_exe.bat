@echo off

pyinstaller --onefile --noconsole --clean ^
--icon="D:\Seminar Research - Sem 6th\YOLOv8\ZA - GUI Script\star.ico" ^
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
"D:\Seminar Research - Sem 6th\YOLOv8\ZA - GUI Script\GUI_Code.py"
