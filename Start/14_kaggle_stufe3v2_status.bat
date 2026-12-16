@echo off
REM Status des Kaggle-Notebooks Stufe 3 abfragen, bei Fertigstellung Ergebnisse holen
cd /d "%~dp0.."
set LOG=kaggle_upload\status_log_stufe3v2.txt
echo Abfrage %DATE% %TIME% > %LOG%
kaggle kernels status simon1543/ba-stufe3-fpo >> %LOG% 2>&1
findstr /i "COMPLETE ERROR CANCEL" %LOG% >nul && (
  echo Hole Ergebnisse ... >> %LOG%
  kaggle kernels output simon1543/ba-stufe3-fpo -p kaggle_output\stufe3_fpo_v2 -o >> %LOG% 2>&1
)
echo Ende >> %LOG%
