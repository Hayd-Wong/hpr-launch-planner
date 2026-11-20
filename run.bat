@echo off
rem Double-click this file to start the HPR Launch Planner on Windows.
rem The first run creates a private Python environment in .venv and installs the
rem requirements, which takes a few minutes. Later runs start in seconds.
cd /d "%~dp0"
set "PY=python"
where py >/dev/null 2>/dev/null && set "PY=py -3"
if exist ".venv\Scripts\python.exe" goto install
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >/dev/null 2>/dev/null || goto needpython
echo Creating the Python environment (.venv) ...
%PY% -m venv .venv || goto needpython
:install
fc /b requirements.txt ".venv\installed-requirements.txt" >/dev/null 2>/dev/null && goto run
echo Installing the requirements (the first run takes a few minutes) ...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
copy /y requirements.txt ".venv\installed-requirements.txt" >nul
:run
echo Starting the launch planner. Close this window (or press Ctrl+C) to stop it.
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof
:needpython
echo.
echo Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" in the installer, then run this again.
pause
exit /b 1
:failed
echo.
echo Installing the requirements failed; see the messages above.
pause
exit /b 1
