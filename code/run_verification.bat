@echo off
rem Verification of the mathematical model (Appendix B of the article): 288 short runs of the program on an instance with three orders,
rem then the checks and the exact solution in Python. Results: results_verification
cd /d "%~dp0"
set "PY="
for %%p in (python py) do if not defined PY %%p -c "import sys; sys.exit(sys.version_info < (3, 9))" >nul 2>nul && set "PY=%%p"
if not defined PY goto no_python
%PY% -c "import numpy, pandas, scipy" >nul 2>nul || goto no_packages
if not exist ffs_ipds_run.exe call "%~dp0build.bat"
if not exist ffs_ipds_run.exe goto end
for %%m in (NSGA2 Q20 Q80) do "%~dp0ffs_ipds_run.exe" --method %%m --combo all --set calibration --instances 0 --data verification\small_instances.txt --results results_verification || goto failed
%PY% -B verification\verify_model.py || goto failed
goto end
:no_python
echo The verification needs Python 3.9 or later (https://www.python.org).
goto end
:no_packages
echo The verification needs three Python packages. Install them with
echo   %PY% -m pip install -r "%~dp0analysis\requirements.txt"
goto end
:failed
echo STOPPED WITH AN ERROR, see the message above.
:end
pause
