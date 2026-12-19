@echo off
rem Double-click to open the Trade Copilot in its own window. Keep the black window open while you use it.
cd /d "%~dp0"
title Trade Copilot
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist copilot.json copy copilot.example.json copilot.json >nul
if not exist "%USERPROFILE%\Desktop\Trade Copilot.lnk" powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\Trade Copilot.lnk'); $s.TargetPath='%~f0'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0mini_bot\static\icon.ico'; $s.WindowStyle=7; $s.Save()" >nul 2>&1
python -m mini_bot.copilot_app --config copilot.json --app
if errorlevel 1 pause
