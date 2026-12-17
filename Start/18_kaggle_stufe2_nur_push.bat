@echo off
REM Stufe 2 (YOLO26n) Notebook neu starten, ohne Daten-Upload
cd /d "%~dp0.."
set LOG=kaggle_upload\upload_log_stufe2_push.txt
echo Start %DATE% %TIME% > %LOG%
kaggle kernels push -p kaggle_upload\stufe2_notebook >> %LOG% 2>&1
kaggle kernels status simon1543/ba-stufe2-yolo >> %LOG% 2>&1
kaggle datasets status simon1543/ba-stufe2-daten >> %LOG% 2>&1
echo Ende >> %LOG%
