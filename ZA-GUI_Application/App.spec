import sys; sys.setrecursionlimit(5000)

# -*- mode: python ; coding: utf-8 -*-

from PyInstaller.utils.hooks import (
    collect_submodules, collect_all, copy_metadata, collect_dynamic_libs
)
import glob
import os

# === App Folder ===
import os
app_base = os.path.abspath(os.getcwd())

# === All source folders to include ===
datas = []
binaries = []

# Add all .py files in source subfolders as data
for subdir in ['datasets', 'trainer', 'utils', 'widgets']:
    src_dir = os.path.join(app_base, subdir)
    if os.path.isdir(src_dir):
        datas += [(os.path.join(src_dir, f), os.path.join(subdir)) 
                  for f in os.listdir(src_dir) if f.endswith('.py')]

# Include static files
datas += [('icon.ico', '.')]

# === Hidden imports and metadata ===
hiddenimports = [
    'jaraco.text', 'jaraco.functools', 'ultralytics', 
    'torch._C', 'multiprocessing.spawn', 'PyQt6.sip', 'appdirs',
    'psutil'
]

# Metadata dependencies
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
    ['main.py'],
    pathex=[app_base],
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
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.ico',
)
