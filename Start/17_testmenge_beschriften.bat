@echo off
REM Eigene Fotos (Daten\testmenge\fotos) beschriften: 4 Ecken + Nummer, ohne Vorschlaege
cd /d "%~dp0.."
python -c "import PIL, tkinter" 2>nul || python -m pip install pillow
python Code\testmenge_tool.py
if errorlevel 1 pause
