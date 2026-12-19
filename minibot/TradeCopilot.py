"""Trade Copilot as a desktop app: double-click it (or the built TradeCopilot.exe) and it opens in its own window.

Your settings (copilot.json), journal and alerts are kept in the same folder as this file or the .exe. On first
start it copies copilot.example.json to copilot.json. If the Copilot is already running it just opens the window.
"""
import os
import shutil
import sys


def main() -> None:
    frozen = getattr(sys, "frozen", False)
    home = os.path.dirname(sys.executable if frozen else os.path.abspath(__file__))
    bundle = getattr(sys, "_MEIPASS", home)
    os.chdir(home)
    if not os.path.exists("copilot.json"):
        shutil.copy(os.path.join(bundle, "copilot.example.json"), "copilot.json")
        print("Made copilot.json from the example: set your account size there.")
    sys.path.insert(0, home)
    from mini_bot.copilot_app import main as run
    run(["--config", "copilot.json", "--folder", home, "--app", *sys.argv[1:]])


if __name__ == "__main__":
    main()
