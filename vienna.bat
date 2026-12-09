@echo off
rem Vienna Daily menu. Double-click it (or a desktop shortcut to it). All logic is in
rem vienna_daily\devtools\menu.py; this file only checks the folder and starts it.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist "pyproject.toml" goto wrongplace
if not exist "vienna_daily\devtools\menu.py" goto wrongplace
if not exist ".venv\Scripts\python.exe" (
  echo The .venv folder is missing. Set it up first: see README.md, "Setup".
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m vienna_daily.devtools.menu
set code=%errorlevel%
rem Keep the window open after an error so the message can be read.
if not "%code%"=="0" pause
exit /b %code%

:wrongplace
echo vienna.bat must stay in the Vienna Daily project folder (next to pyproject.toml).
pause
exit /b 1
