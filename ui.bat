@echo off
REM Launch the Streamlit experiment UI. Usage: ui.bat  (chay tu thu muc goc du an)
set PYTHONIOENCODING=utf-8
"%~dp0.venv\Scripts\streamlit.exe" run "%~dp0experiment\ui.py" %*
