"""Build TradeCopilot.exe (Windows) or TradeCopilot (Mac/Linux): one file that runs without installing Python.

    python -m pip install pyinstaller
    python build_app.py

The app appears in dist/. Put it in any folder (it keeps copilot.json and your journal next to itself) and pin it
to the taskbar or Start menu. Build it on the computer type you'll use it on: a Windows build only runs on Windows.
"""
import importlib.util
import os

import PyInstaller.__main__

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sep = os.pathsep
args = [
    "TradeCopilot.py", "--name", "TradeCopilot", "--onefile", "--noconfirm",
    "--icon", os.path.join("mini_bot", "static", "icon.ico"),
    "--add-data", f"{os.path.join('mini_bot', 'copilot.html')}{sep}mini_bot",
    "--add-data", f"{os.path.join('mini_bot', 'static')}{sep}{os.path.join('mini_bot', 'static')}",
    "--add-data", f"copilot.example.json{sep}.",
    "--collect-submodules", "mini_bot",
    "--hidden-import", "ccxt",
    "--exclude-module", "sklearn", "--exclude-module", "matplotlib", "--exclude-module", "pytest",
]
if importlib.util.find_spec("SmartApi"):          # Angel One orders work in the app only if this was installed
    args += ["--collect-submodules", "SmartApi"]
PyInstaller.__main__.run(args)
print("\nDone: your app is in", os.path.join(here, "dist"))
