@echo off
REM Stufe 2 mit YOLO26m auf Kaggle starten (Daten-Dataset ist bereits aktuell)
cd /d "%~dp0.."
set LOG=kaggle_upload\upload_log_stufe2m.txt
echo Start %DATE% %TIME% > %LOG%
kaggle kernels push -p kaggle_upload\stufe2m_notebook >> %LOG% 2>&1
kaggle kernels status simon1543/ba-stufe2-yolo-m >> %LOG% 2>&1
echo Ende >> %LOG%
