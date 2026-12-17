@echo off
REM Status des Kaggle-Notebooks Stufe 2 (YOLO26m) abfragen, bei Fertigstellung Ergebnisse holen
cd /d "%~dp0.."
set LOG=kaggle_upload\status_log_stufe2m.txt
echo Abfrage %DATE% %TIME% > %LOG%
kaggle kernels status simon1543/ba-stufe2-yolo-m >> %LOG% 2>&1
findstr /i "COMPLETE ERROR CANCEL" %LOG% >nul && (
  echo Hole Ergebnisse ... >> %LOG%
  kaggle kernels output simon1543/ba-stufe2-yolo-m -p kaggle_output\stufe2_yolo_m_v3 -o >> %LOG% 2>&1
)
echo Ende >> %LOG%
