@echo off
cd /d "%~dp0.."
REM Usage: tools\backup.cmd D:\dehaze_backup   (copies runs, results, code; skips data and venv)
robocopy runs %1\runs /E /XD __pycache__ >nul
copy /Y results.tsv %1\ >nul
copy /Y baseline.json %1\ >nul
echo backed up to %1
