@echo off
REM Stufe 3 (CRNN) auf Kaggle: Dataset hochladen/aktualisieren, dann Notebook starten
cd /d "%~dp0.."
set LOG=kaggle_upload\upload_log.txt
echo Start %DATE% %TIME% > %LOG%
where kaggle >> %LOG% 2>&1 || (echo Kaggle-CLI nicht gefunden >> %LOG% & echo Kaggle-CLI nicht gefunden & pause & exit /b 1)
kaggle datasets status simon1543/ba-stufe3-daten >> %LOG% 2>&1
if errorlevel 1 (
  echo Lege Dataset an ...
  kaggle datasets create -p kaggle_upload\stufe3_daten --dir-mode zip >> %LOG% 2>&1
) else (
  echo Aktualisiere Dataset ...
  kaggle datasets version -p kaggle_upload\stufe3_daten -m "Update" --dir-mode zip >> %LOG% 2>&1
)
echo Warte, bis Kaggle das Dataset verarbeitet hat ...
set /a N=0
:warte
set /a N+=1
if %N% GTR 45 (echo Dataset nach 15 min nicht bereit, Abbruch >> %LOG% & type %LOG% & pause & exit /b 1)
timeout /t 20 /nobreak >nul
set ST=
for /f "delims=" %%s in ('kaggle datasets status simon1543/ba-stufe3-daten 2^>nul') do set ST=%%s
echo Status: %ST%
echo Status: %ST% >> %LOG%
if /i not "%ST%"=="ready" goto warte
echo Starte Notebook ...
kaggle kernels push -p kaggle_upload\stufe3_notebook >> %LOG% 2>&1
kaggle kernels status simon1543/ba-stufe3-crnn >> %LOG% 2>&1
echo Fertig. Protokoll: %LOG% >> %LOG%
type %LOG%
pause
