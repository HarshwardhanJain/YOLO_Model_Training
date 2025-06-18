import sys; sys.setrecursionlimit(5000)

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import (
    collect_submodules, collect_all, copy_metadata, collect_dynamic_libs
)

# === Hidden imports and metadata ===
datas = []
binaries = []
hiddenimports = [
    'jaraco.text', 'jaraco.functools', 'ultralytics', 
    'torch._C', 'multiprocessing.spawn', 'PyQt6.sip', 'appdirs',
    'psutil'
]

# === Metadata dependencies ===
binaries += collect_dynamic_libs('torch')
datas += copy_metadata('torch')
datas += copy_metadata('ultralytics')
datas += copy_metadata('PyYAML')
datas += copy_metadata('jaraco.text')
datas += copy_metadata('jaraco.functools')
datas += copy_metadata('appdirs')
datas += copy_metadata('setuptools')
datas += copy_metadata('wheel')
datas += copy_metadata('PyQt6')
datas += copy_metadata('psutil')
datas += [('icon.ico', '.')]
sitepkg = r'C:\Users\Jain\AppData\Local\Programs\Python\Python311\Lib\site-packages\ultralytics'

datas += [
    # v8
    (sitepkg + r'\cfg\models\v8\yolov8.yaml',      'ultralytics/cfg/models/v8'),
    (sitepkg + r'\cfg\models\v8\yolov8-obb.yaml',  'ultralytics/cfg/models/v8'),

    # v9
    (sitepkg + r'\cfg\models\v9\yolov9c.yaml',     'ultralytics/cfg/models/v9'),
    (sitepkg + r'\cfg\models\v9\yolov9e.yaml',     'ultralytics/cfg/models/v9'),
    (sitepkg + r'\cfg\models\v9\yolov9m.yaml',     'ultralytics/cfg/models/v9'),
    (sitepkg + r'\cfg\models\v9\yolov9s.yaml',     'ultralytics/cfg/models/v9'),
    (sitepkg + r'\cfg\models\v9\yolov9t.yaml',     'ultralytics/cfg/models/v9'),

    # v10
    (sitepkg + r'\cfg\models\v10\yolov10b.yaml',   'ultralytics/cfg/models/v10'),
    (sitepkg + r'\cfg\models\v10\yolov10l.yaml',   'ultralytics/cfg/models/v10'),
    (sitepkg + r'\cfg\models\v10\yolov10m.yaml',   'ultralytics/cfg/models/v10'),
    (sitepkg + r'\cfg\models\v10\yolov10n.yaml',   'ultralytics/cfg\models\v10'),
    (sitepkg + r'\cfg\models\v10\yolov10s.yaml',   'ultralytics/cfg\models\v10'),
    (sitepkg + r'\cfg\models\v10\yolov10x.yaml',   'ultralytics/cfg\models\v10'),

    # v11
    (sitepkg + r'\cfg\models\v11\yolo11.yaml',     'ultralytics/cfg/models/v11'),
    (sitepkg + r'\cfg\models\v11\yolo11-obb.yaml', 'ultralytics/cfg/models/v11'),

    # v12
    (sitepkg + r'\cfg\models\v12\yolo12.yaml',     'ultralytics/cfg/models/v12'),
    (sitepkg + r'\cfg\models\v12\yolo12-obb.yaml', 'ultralytics/cfg\models\v12'),
]

# === Submodules ===
hiddenimports += collect_submodules('torch')
hiddenimports += collect_submodules('ultralytics')
hiddenimports += collect_submodules('jaraco.text')
hiddenimports += collect_submodules('jaraco.functools')
hiddenimports += collect_submodules('appdirs')

# === PyQt6 support ===
tmp_ret = collect_all('PyQt6')
datas += tmp_ret[0]
binaries += tmp_ret[1]
hiddenimports += tmp_ret[2]

# === Analysis ===
# Set the pathex to the folder containing your GUI script and icon.
a = Analysis(
    ['GUI_Code.py', 'in_memory_dataset.py'],
    pathex=['D:\\Seminar Research - Sem 6th\\YOLOv8\\ZA-GUI-Script'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

# === Executable with icon ===
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='GUI_Code',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # Set to True now; change to False once debugging is complete if desired.
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.ico',
)
