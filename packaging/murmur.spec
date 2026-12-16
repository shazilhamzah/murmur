# PyInstaller spec for Murmur (one-folder, windowed). Build: python -m PyInstaller packaging/murmur.spec --noconfirm --clean
import os
from PyInstaller.utils.hooks import collect_all

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
datas, binaries, hiddenimports = [], [], ["pystray._win32"]
for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "av", "tokenizers", "sounddevice", "_sounddevice_data"):
    try:
        d, b, h = collect_all(pkg)
    except Exception:
        continue
    datas += d; binaries += b; hiddenimports += h
datas += [
    (os.path.join(ROOT, "murmur", "ui", "web"), os.path.join("murmur", "ui", "web")),
    (os.path.join(ROOT, "murmur", "assets"), os.path.join("murmur", "assets")),
]

a = Analysis(
    [os.path.join(ROOT, "run.py")],
    pathex=[ROOT],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "pytest", "matplotlib", "IPython"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Murmur",
    console=False,
    icon=os.path.join(ROOT, "murmur", "assets", "murmur.ico"),
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="Murmur")
