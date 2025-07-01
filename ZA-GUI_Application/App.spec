import sys
sys.setrecursionlimit(5000)

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import (
    collect_submodules, collect_all, copy_metadata, collect_dynamic_libs
)
import os

# === App Folder ===
# Always use the directory where this spec file is located as base
app_base = os.path.abspath(os.getcwd())

# === Only include the files explicitly listed ===
datas = [
    (os.path.join(app_base, 'ZA-GUI_Application', 'main.py'),      'ZA-GUI_Application'),
    (os.path.join(app_base, 'ZA-GUI_Application', '__init__.py'),  'ZA-GUI_Application'),
    (os.path.join(app_base, 'ZA-GUI_Application', 'icon.ico'),     'ZA-GUI_Application'),

    # Datasets
    (os.path.join(app_base, 'ZA-GUI_Application', 'datasets', 'in_memory_dataset.py'), 'ZA-GUI_Application/datasets'),
    (os.path.join(app_base, 'ZA-GUI_Application', 'datasets', '__init__.py'),          'ZA-GUI_Application/datasets'),

    # Trainer
    (os.path.join(app_base, 'ZA-GUI_Application', 'trainer', 'training_worker.py'),    'ZA-GUI_Application/trainer'),
    (os.path.join(app_base, 'ZA-GUI_Application', 'trainer', '__init__.py'),           'ZA-GUI_Application/trainer'),

    # Utils
    (os.path.join(app_base, 'ZA-GUI_Application', 'utils', 'logging_utils.py'),        'ZA-GUI_Application/utils'),
    (os.path.join(app_base, 'ZA-GUI_Application', 'utils', 'process_utils.py'),        'ZA-GUI_Application/utils'),
    (os.path.join(app_base, 'ZA-GUI_Application', 'utils', '__init__.py'),             'ZA-GUI_Application/utils'),

    # Widgets
    (os.path.join(app_base, 'ZA-GUI_Application', 'widgets', 'ClassesWidget.py'),      'ZA-GUI_Application/widgets'),
    (os.path.join(app_base, 'ZA-GUI_Application', 'widgets', '__init__.py'),           'ZA-GUI_Application/widgets'),
]

# === Hidden imports and metadata ===
hiddenimports = [
    'jaraco.text', 'jaraco.functools', 'ultralytics',
    'torch._C', 'multiprocessing.spawn', 'PyQt6.sip', 'appdirs',
    'psutil'
]

# Metadata dependencies
binaries = []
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

# Submodules
hiddenimports += collect_submodules('torch')
hiddenimports += collect_submodules('ultralytics')
hiddenimports += collect_submodules('jaraco.text')
hiddenimports += collect_submodules('jaraco.functools')
hiddenimports += collect_submodules('appdirs')

# PyQt6 support
tmp_ret = collect_all('PyQt6')
datas += tmp_ret[0]
binaries += tmp_ret[1]
hiddenimports += tmp_ret[2]

# === Analysis ===
a = Analysis(
    [os.path.join(app_base, 'ZA-GUI_Application', 'main.py')],
    pathex=[os.path.join(app_base, 'ZA-GUI_Application')],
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
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(app_base, 'ZA-GUI_Application', 'icon.ico'),
)
