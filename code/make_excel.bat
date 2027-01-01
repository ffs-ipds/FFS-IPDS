@echo off
rem Makes the Excel files from the CSV files of the program. The run_*.bat files call it when the runs are finished.
rem   make_excel.bat              all result folders (results, results_taguchi, results_example)
rem   make_excel.bat FOLDER       one result folder
cd /d "%~dp0"
set "PY="
for %%p in (python py) do if not defined PY %%p -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul && set "PY=%%p"
if not defined PY goto no_python
%PY% -c "import numpy, pandas, scipy" >nul 2>nul || goto no_packages
echo Making the Excel files (the main experiment takes about a minute)
%PY% -B analysis\make_excel.py %*
goto end
:no_python
echo The CSV files are ready. The Excel files need Python 3.9 or later (https://www.python.org).
echo After the installation start make_excel.bat; the runs are not repeated.
goto end
:no_packages
echo The CSV files are ready. The Excel files need three Python packages. Install them with
echo   %PY% -m pip install -r "%~dp0analysis\requirements.txt"
echo and start make_excel.bat; the runs are not repeated.
:end
if "%~1"=="" pause
exit /b 0
